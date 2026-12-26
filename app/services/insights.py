"""Read side: Today dashboard, patterns, forecast, weekly report (FR-11, FR-16, FR-19, FR-22, FR-23, Algorithm 8).

Rules followed throughout: insufficient data => explicit "unavailable" + message, never fabricated
values (Algorithm 8 step 11); model outputs, historical summaries and rule-based warnings are kept
in separate fields so their source is clear (Section 5.1.13).
"""

from collections import Counter
from datetime import date, timedelta
from statistics import StatisticsError, correlation, mean
from typing import Any

from app.core.messages import MSG
from app.core.timeutil import local_today
from app.db.firestore import LogDoc, User
from app.domain.enums import (
    AnalysisStatus,
    Friction,
    Level,
    Mood,
    Progress,
    RiskLevel,
    Stress,
    TimeBucket,
    Workload,
    level_from_score,
)
from app.ml.explain import LogContext, top_factors
from app.ml.registry import get_registry
from app.services import habits as habit_service
from app.services.features import Features, compute_features, warning_texts
from app.services.jitai import study_recommendation
from app.services.pipeline import all_log_dates, eligible_from, ensure_analysis, recent_logs, to_point
from app.services.scores import consistency_series, current_consistency, projected_consistency

MIN_TREND_LOGS = 2  # BR-03
MIN_FORECAST_LOGS = 3
MIN_PATTERN_LOGS = 7
MIN_BUCKET_LOGS = 3
CORRELATION_THRESHOLD = 0.3  # FR-11 |r| >= 0.3
MOOD_VALUE = {Mood.LOW: 0, Mood.NEUTRAL: 1, Mood.GOOD: 2}


def _scored(rows: list[LogDoc]) -> list[LogDoc]:
    return [r for r in rows if r.pct("productivity") is not None]


# ---------------- patterns (FR-11) ----------------
def time_of_day(rows: list[LogDoc]) -> dict[str, Any]:
    scored = _scored(rows)
    if len(scored) < MIN_PATTERN_LOGS:
        return {
            "available": False,
            "message": MSG["INSIGHTS_LOCKED"].format(n=len(scored)),
            "buckets": [],
            "best_bucket": None,
        }
    buckets = []
    for b in TimeBucket:
        rs = [r for r in scored if r.data.get("time_bucket") == b.value]
        enough = len(rs) >= MIN_BUCKET_LOGS
        buckets.append(
            {
                "bucket": b.value,
                "count": len(rs),
                "enough": enough,
                "avg_productivity": round(mean(r.pct("productivity") for r in rs)) if enough else None,  # type: ignore[misc]
                "avg_focus": round(mean(r.pct("focus") for r in rs)) if enough else None,  # type: ignore[misc]
                "message": None if enough else MSG["BUCKET_NOT_ENOUGH"],
            }
        )
    candidates = [b for b in buckets if b["enough"]]
    best = max(candidates, key=lambda b: b["avg_productivity"])["bucket"] if candidates else None
    return {"available": True, "message": None, "buckets": buckets, "best_bucket": best}


def correlations(rows: list[LogDoc]) -> dict[str, Any]:
    scored = _scored(rows)
    if len(scored) < MIN_PATTERN_LOGS:
        return {"available": False, "message": MSG["INSIGHTS_LOCKED"].format(n=len(scored)), "items": []}
    sleep = [r.data["sleep_hours"] for r in scored]
    mood = [MOOD_VALUE[Mood(r.data["mood"])] for r in scored]
    items = []
    for target in ("productivity", "focus"):
        ys = [r.pct(target) for r in scored]
        for x_name, xs in (("sleep", sleep), ("mood", mood)):
            try:
                r = correlation(xs, ys)  # type: ignore[arg-type]
            except StatisticsError:  # constant input (e.g. same mood every day)
                continue
            if abs(r) >= CORRELATION_THRESHOLD:
                direction = "higher" if r > 0 else "lower"
                better = "Better sleep" if x_name == "sleep" else "A better mood"
                items.append(
                    {
                        "x": x_name,
                        "y": target,
                        "r": round(r, 2),
                        "text": f"{better} tends to come with {direction} {target} for you (r = {r:.2f}).",
                    }
                )
    return {"available": True, "message": None, "items": items}


# ---------------- dashboard (FR-22) ----------------
def _ctx(lg: LogDoc) -> LogContext:
    d, a = lg.data, lg.analysis
    friction = a.get("friction_type")
    return LogContext(
        d["sleep_hours"],
        Stress(d["stress"]),
        Workload(d["workload"]),
        Progress(d["progress"]),
        Friction(friction) if friction else None,
        (d.get("features") or {}).get("sleep_avg_7day"),
        Mood(d["mood"]) if d.get("mood") else None,
    )


def _features_obj(f: dict[str, Any]) -> Features:
    return Features(
        sleep_avg_7day=f.get("sleep_avg_7day"),
        consecutive_low_mood=f.get("consecutive_low_mood", 0),
        skipped_log_days=f.get("skipped_log_days", 0),
        consecutive_low_progress=f.get("consecutive_low_progress", 0),
        repeated_not_started=f.get("repeated_not_started", 0),
        workload_high_progress_low=f.get("workload_high_progress_low", False),
        routine_disruption_flag=f.get("routine_disruption_flag"),
        log_consistency_rate=f.get("log_consistency_rate"),
        procrastination_risk=RiskLevel(f.get("procrastination_risk", "Low")),
        active_risk_signals=list(f.get("active_risk_signals") or []),
    )


def _log_out(lg: LogDoc) -> dict[str, Any]:
    d = lg.data
    return {
        k: d.get(k)
        for k in (
            "log_date",
            "sleep_hours",
            "stress",
            "workload",
            "mood",
            "progress",
            "time_bucket",
            "created_at",
            "updated_at",
        )
    }


def _analysis_out(lg: LogDoc, best_bucket: str | None) -> dict[str, Any]:
    a, f = lg.analysis, lg.data.get("features") or {}
    status = a.get("status", AnalysisStatus.UNAVAILABLE.value)
    ready = status != AnalysisStatus.UNAVAILABLE.value
    friction = a.get("friction_type")
    shap = a.get("shap") or {}
    ctx = _ctx(lg)
    focus = lg.target("focus").get("level")
    risk = f.get("procrastination_risk")
    return {
        "status": status,
        "message": None if ready else MSG["MSG-12"],
        "model_version": a.get("model_version"),
        "productivity": lg.target("productivity") or None if ready else None,
        "focus": lg.target("focus") or None if ready else None,
        "friction": (
            {"label": friction, "confidence": a["friction_probs"][friction], "probs": a["friction_probs"]}
            if ready and friction
            else None
        ),
        "explanations": (
            {t: top_factors(shap[t], ctx) if shap.get(t) else None for t in ("productivity", "focus")}
            if ready
            else None
        ),
        "procrastination": (
            {
                "risk": risk,
                "signals": f.get("active_risk_signals", []),
                "banner": MSG["PROCRASTINATION_HIGH"] if risk == RiskLevel.HIGH.value else None,
            }
            if f
            else None
        ),
        "warnings": warning_texts(_features_obj(f)) if f else [],
        "intervention": lg.data.get("intervention"),
        "suggestion": study_recommendation(
            Level(focus) if ready and focus else None,
            TimeBucket(best_bucket) if best_bucket else None,
        ),
    }


def dashboard(user: User, *, retry_analysis: bool = True) -> dict[str, Any]:
    """`retry_analysis=False` right after a submit: the pipeline has just run, don't run it twice."""
    today = local_today(user.timezone)
    since = today - timedelta(days=29)
    rows = recent_logs(user, since, today)
    if retry_analysis and rows and ensure_analysis(user, rows[-1]):
        rows = recent_logs(user, since, today)
    latest = rows[-1] if rows else None

    dates = all_log_dates(user)
    _, consistency = current_consistency(dates, eligible_from(user), today)
    tod = time_of_day(rows)
    has_today = bool(latest and latest.log_date == today)
    return {
        "date": today,
        "has_log_today": has_today,
        "no_log_message": None if has_today else MSG["NO_LOG_TODAY"],
        "consistency": consistency,
        "resistency": habit_service.user_resistency(user),
        "total_logs": len(dates),
        "last_log": _log_out(latest) if latest else None,
        "analysis": _analysis_out(latest, tod["best_bucket"]) if latest else None,
        "trend_7d": _trend(rows, today, len(dates)),
        "time_of_day": tod,
        "patterns": correlations(rows),
    }


def _trend(rows: list[LogDoc], today: date, total: int) -> dict[str, Any]:
    """7 points, one per day; missing days are gaps (null), FR-22 acceptance."""
    by_date = {r.log_date: r for r in rows}
    points = []
    for i in range(6, -1, -1):
        d = today - timedelta(days=i)
        r = by_date.get(d)
        points.append(
            {
                "date": d,
                "label": d.strftime("%a"),
                "productivity_pct": r.pct("productivity") if r else None,
                "productivity_level": r.target("productivity").get("level") if r else None,
                "focus_pct": r.pct("focus") if r else None,
                "focus_level": r.target("focus").get("level") if r else None,
            }
        )
    ok = total >= MIN_TREND_LOGS
    return {"available": ok, "message": None if ok else MSG["MSG-13a"], "points": points}


# ---------------- forecast (FR-16) ----------------
def _mode_recent(values: list[str]) -> str:
    """Most common value; ties go to the most recent one."""
    counts = Counter(values)
    top = max(counts.values())
    return next(v for v in reversed(values) if counts[v] == top)


def forecast(user: User) -> dict[str, Any]:
    today = local_today(user.timezone)
    logs = recent_logs(user, today - timedelta(days=29), today)
    if len(logs) < MIN_FORECAST_LOGS:
        return {"available": False, "message": MSG["MSG-13b"]}

    recent = logs[-3:]
    projected = {
        "sleep_hours": round(mean(lg.data["sleep_hours"] for lg in recent) * 2) / 2,
        "stress": Stress(_mode_recent([lg.data["stress"] for lg in recent])),
        "workload": Workload(_mode_recent([lg.data["workload"] for lg in recent])),
        "progress": Progress(_mode_recent([lg.data["progress"] for lg in recent])),
        "mood": Mood(_mode_recent([lg.data["mood"] for lg in recent])),
    }
    hs, _ = current_consistency(all_log_dates(user), eligible_from(user), today)
    feats = compute_features([to_point(lg) for lg in logs], logs[-1].log_date, eligible_from(user))
    base = {
        "date": today + timedelta(days=1),
        "assumed_inputs": projected,
        "consistency": projected_consistency(hs),
        "resistency": habit_service.user_resistency(user),
        "warnings": warning_texts(feats),
        "procrastination_risk": feats.procrastination_risk,
    }
    registry = get_registry()
    if not registry.ensure_loaded():
        return {"available": False, "message": MSG["MSG-12"], **base}
    out = registry.predict(**projected)
    ctx = LogContext(
        projected["sleep_hours"],
        projected["stress"],
        projected["workload"],
        projected["progress"],
        out.friction,
        feats.sleep_avg_7day,
        projected["mood"],
    )
    return {
        "available": True,
        "message": None,
        **base,
        "model_version": out.model_version,
        "friction": {"label": out.friction, "probs": out.friction_probs},
        "productivity": {"level": out.productivity.level, "pct": out.productivity.pct, "probs": out.productivity.probs},
        "focus": {"level": out.focus.level, "pct": out.focus.pct, "probs": out.focus.probs},
        "explanations": {
            "productivity": top_factors(out.productivity.contributions, ctx) if out.productivity.shap_ok else None,
            "focus": top_factors(out.focus.contributions, ctx) if out.focus.shap_ok else None,
        },
    }


# ---------------- weekly report (FR-23) ----------------
def weekly_report(user: User, week_start: date | None = None) -> dict[str, Any]:
    today = local_today(user.timezone)
    start = week_start or (today - timedelta(days=today.weekday()))  # Monday
    end = start + timedelta(days=6)
    rows = _scored(recent_logs(user, start, min(end, today)))
    base = {"week_start": start, "week_end": end, "checkins": len(rows)}
    if len(rows) < 3:
        return {**base, "available": False, "message": MSG["WEEK_NOT_ENOUGH"]}

    prod = [r.pct("productivity") for r in rows]
    focus = [r.pct("focus") for r in rows]
    best = max(rows, key=lambda r: r.pct("productivity") or 0)
    frictions = Counter(f for r in rows if (f := r.analysis.get("friction_type")))
    series = consistency_series(all_log_dates(user), eligible_from(user), min(end, today))
    before = next((p.score for p in reversed(series) if p.day < start), 0)
    after = series[-1].score if series else 0
    avg_p, avg_f = round(mean(prod)), round(mean(focus))  # type: ignore[arg-type]
    return {
        **base,
        "available": True,
        "message": None,
        "avg_productivity": {"pct": avg_p, "level": level_from_score(avg_p)},
        "avg_focus": {"pct": avg_f, "level": level_from_score(avg_f)},
        "best_day": {"date": best.log_date, "label": best.log_date.strftime("%A")},
        "most_frequent_friction": frictions.most_common(1)[0][0] if frictions else None,
        "consistency_change": after - before,
    }


def consistency_history(user: User, days: int) -> list[dict[str, Any]]:
    series = consistency_series(all_log_dates(user), eligible_from(user), local_today(user.timezone))
    return [{"date": p.day, "score": p.score} for p in series[-days:]]
