"""Daily-log pipeline (UC-05, SD-2, Algorithm 1) on Firestore.

  validate -> SAVE LOG (transaction, NFR-R1) -> [yesterday's self-rating -> yesterday's log]
           -> features -> XGBoost -> RF x2 -> SHAP
           -> habit inference -> Consistency/Resistency -> JITAI -> notifications

Everything after the log write is best-effort: a failure is logged, the log is kept and analysis
is retried lazily on the next dashboard load (up to MAX_ANALYSIS_ATTEMPTS, NFR-R2).
All results are embedded in the log document (one read for the dashboard).
"""

import logging
from collections import Counter
from datetime import date, timedelta
from typing import Any

from fastapi import status
from google.cloud import firestore
from google.cloud.firestore import FieldFilter

from app.core.config import settings
from app.core.errors import AppError
from app.core.firebase import get_db
from app.core.timeutil import local_now, time_bucket, utcnow
from app.db.firestore import LogDoc, User, day_id, logs_col
from app.domain.enums import AnalysisStatus, Friction, Level, NotificationKind, Stress
from app.ml.registry import ModelRegistry, get_registry
from app.schemas.log import DailyLogIn, OutcomeIn
from app.services import habits as habit_service
from app.services import notifications as notif
from app.services.features import FEATURE_DEFINITION_VERSION, LogPoint, compute_features
from app.services.jitai import JitaiInput, select_intervention, should_alert
from app.services.scores import current_consistency

log = logging.getLogger("app.pipeline")

HISTORY_DAYS = 30
FRICTION_FREQ_WINDOW = 14
LOG_FIELDS = ("sleep_hours", "stress", "workload", "mood", "progress")


def eligible_from(user: User) -> date:
    """First local day the student could log (days before never count as skipped)."""
    return local_now(user.timezone, user.created_at).date()


def to_point(lg: LogDoc) -> LogPoint:
    d = lg.data
    return LogPoint(lg.log_date, d["sleep_hours"], d["mood"], d["workload"], d["progress"], d["local_minutes"])


def all_log_dates(user: User) -> list[date]:
    """Dates only (field mask => tiny reads), for the Consistency Score."""
    return [date.fromisoformat(s.id) for s in logs_col(user.uid).select([]).stream()]


def recent_logs(user: User, since: date, until: date) -> list[LogDoc]:
    q = (
        logs_col(user.uid)
        .where(filter=FieldFilter("log_date", ">=", day_id(since)))
        .where(filter=FieldFilter("log_date", "<=", day_id(until)))
        .order_by("log_date")
    )
    return [LogDoc.from_snapshot(s) for s in q.stream()]


def get_log(user: User, d: date) -> LogDoc | None:
    snap = logs_col(user.uid).document(day_id(d)).get()
    return LogDoc.from_snapshot(snap) if snap.exists else None


# ---------------- submit ----------------
def submit_log(user: User, data: DailyLogIn) -> LogDoc:
    if not user.onboarded:
        raise AppError(status.HTTP_409_CONFLICT, "onboarding_required", "Please finish onboarding first.")

    now_local = local_now(user.timezone)
    today = now_local.date()
    ref = logs_col(user.uid).document(day_id(today))
    now = utcnow()
    fields: dict[str, Any] = {
        k: (getattr(data, k).value if k != "sleep_hours" else data.sleep_hours) for k in LOG_FIELDS
    }
    fields["updated_at"] = now

    @firestore.transactional
    def _upsert(txn: firestore.Transaction) -> None:
        snap = ref.get(transaction=txn)
        if snap.exists:  # same-day edit overwrites answers; the first log time/bucket is kept (BR-01)
            txn.update(ref, fields)
        else:
            txn.set(
                ref,
                {
                    **fields,
                    "log_date": day_id(today),
                    "time_bucket": time_bucket(now_local).value,
                    "local_minutes": now_local.hour * 60 + now_local.minute,
                    "created_at": now,
                },
            )

    _upsert(get_db().transaction())  # committed before any ML runs (NFR-R1)
    if data.yesterday is not None:
        record_outcome(user, today - timedelta(days=1), data.yesterday)
    analyse_log(user, today)
    lg = get_log(user, today)
    assert lg is not None
    return lg


# ---------------- retraining labels (next-day self-report) ----------------
OUTCOME_FIELDS = ("productivity", "focus", "friction")


def record_outcome(user: User, log_date: date, outcome: OutcomeIn) -> bool:
    """Store the student's rating of `log_date` on that day's log, next to its inputs and prediction.

    Best-effort: today's log is already committed, so a failure here is logged and never fails the
    check-in. No log that day means no inputs to pair with, so the rating is dropped. Answering again
    replaces the earlier rating; questions left blank keep their earlier answer.
    """
    ref = logs_col(user.uid).document(day_id(log_date))
    try:
        snap = ref.get()
        if not snap.exists:
            return False
        old = (snap.to_dict() or {}).get("outcome") or {}
        new = {k: (getattr(outcome, k).value if getattr(outcome, k) else old.get(k)) for k in OUTCOME_FIELDS}
        ref.update({"outcome": {**new, "source": "next_day_self_report", "recorded_at": utcnow()}})
        return True
    except Exception:
        log.exception("outcome_record_failed day=%s", log_date)
        return False


def outcome_prompt(user: User) -> dict[str, Any]:
    """Which day the "How did yesterday go?" question is about (None if yesterday wasn't logged)."""
    yesterday = local_now(user.timezone).date() - timedelta(days=1)
    lg = get_log(user, yesterday)
    if lg is None:
        return {"log_date": None, "outcome": None}
    return {"log_date": day_id(yesterday), "outcome": lg.data.get("outcome")}


# ---------------- analysis ----------------
def ensure_analysis(user: User, lg: LogDoc) -> bool:
    """Lazy retry for logs whose analysis is missing or failed (NFR-R2). Returns True if it re-ran."""
    a = lg.analysis
    if not a or (
        a.get("status") == AnalysisStatus.UNAVAILABLE and a.get("attempts", 0) < settings.max_analysis_attempts
    ):
        analyse_log(user, lg.log_date)
        return True
    return False


def analyse_log(user: User, log_date: date, registry: ModelRegistry | None = None) -> AnalysisStatus | None:
    registry = registry or get_registry()
    try:
        return _analyse(user, log_date, registry)
    except Exception:
        log.exception("analysis_failed day=%s", log_date)
        try:  # record the failed attempt so retries stay bounded
            logs_col(user.uid).document(day_id(log_date)).update(
                {
                    "analysis.status": AnalysisStatus.UNAVAILABLE.value,
                    "analysis.error": "analysis_error",
                    "analysis.attempts": firestore.Increment(1),
                }
            )
        except Exception:
            log.exception("analysis_failure_record_failed day=%s", log_date)
        return None


def _analyse(user: User, log_date: date, registry: ModelRegistry) -> AnalysisStatus:
    registry.ensure_loaded()
    history = recent_logs(user, log_date - timedelta(days=HISTORY_DAYS - 1), log_date)
    lg = next(h for h in history if h.log_date == log_date)
    d = lg.data
    feats = compute_features([to_point(h) for h in history], log_date, eligible_from(user))

    # --- ML (XGBoost -> RF x2 -> SHAP) ---
    analysis: dict[str, Any] = {"attempts": int(lg.analysis.get("attempts", 0)) + 1, "updated_at": utcnow()}
    if registry.available:
        try:
            out = registry.predict(d["sleep_hours"], d["stress"], d["workload"], d["progress"], d["mood"])
            analysis.update(
                {
                    "status": (
                        AnalysisStatus.OK if out.productivity.shap_ok and out.focus.shap_ok else AnalysisStatus.PARTIAL
                    ).value,
                    "error": None,
                    "model_version": out.model_version,
                    "friction_type": out.friction.value,
                    "friction_probs": out.friction_probs,
                    "productivity": {
                        "level": out.productivity.level.value,
                        "pct": out.productivity.pct,
                        "probs": out.productivity.probs,
                    },
                    "focus": {"level": out.focus.level.value, "pct": out.focus.pct, "probs": out.focus.probs},
                    "shap": {"productivity": out.productivity.contributions, "focus": out.focus.contributions},
                }
            )
        except Exception:
            log.exception("inference_failed day=%s", log_date)
            analysis.update({"status": AnalysisStatus.UNAVAILABLE.value, "error": "inference_error"})
    else:
        analysis.update({"status": AnalysisStatus.UNAVAILABLE.value, "error": registry.reason[:200]})

    friction = analysis.get("friction_type")
    productivity = analysis.get("productivity", {}).get("level")
    focus = analysis.get("focus", {}).get("level")

    # --- Friction frequency over recent analysed logs (today's new value included) ---
    recent = [h.analysis.get("friction_type") for h in history if h.log_date != log_date][-(FRICTION_FREQ_WINDOW - 1) :]
    recent = [f for f in recent if f] + ([friction] if friction else [])
    features = {
        **feats.as_dict(),
        "procrastination_risk": feats.procrastination_risk.value,
        "definition_version": FEATURE_DEFINITION_VERSION,
        "friction_frequency": round(Counter(recent)[friction] / len(recent), 3) if friction and recent else None,
    }

    # --- Habits (FR-08 inference) + scores (FR-25) ---
    habit_service.apply_inference_rules(user, log_date, d)
    hs, consistency = current_consistency(all_log_dates(user), eligible_from(user), log_date)
    resistency = habit_service.user_resistency(user)

    # --- JITAI (one primary intervention per decision point, BR-08) ---
    inp = JitaiInput(
        friction=Friction(friction) if friction else None,
        productivity=Level(productivity) if productivity else None,
        focus=Level(focus) if focus else None,
        procrastination_risk=feats.procrastination_risk,
        stress_today=Stress(d["stress"]),
        consecutive_low_mood=feats.consecutive_low_mood,
    )
    chosen = select_intervention(inp)
    alert = should_alert(inp, chosen)
    intervention = {
        "id": day_id(log_date),
        "rule_id": chosen.rule_id,
        "code": chosen.code,
        "title": chosen.title,
        "message": chosen.message,
        "vent_mode": chosen.vent_mode,
        "channel": "in_app+alert" if alert else "in_app",
        "delivered_at": utcnow(),
        "acted_on": None,
    }

    logs_col(user.uid).document(day_id(log_date)).update(
        {
            "analysis": analysis,
            "features": features,
            "scores": {"habit_strength": hs, "consistency": consistency, "resistency": resistency},
            "intervention": intervention,
        }
    )

    if user.notifications_enabled:
        day = day_id(log_date)
        if chosen.code != "nudge":
            notif.create_once(
                user,
                NotificationKind.INTERVENTION,
                f"{day}:intervention",
                chosen.title,
                chosen.message,
                "/coach?mode=vent" if chosen.vent_mode else "/dashboard",
            )
        if alert:  # BR-09: at most one risk alert per day
            notif.create_once(
                user,
                NotificationKind.ALERT,
                f"{day}:alert",
                "Early warning",
                "Tomorrow may be a tough day. Tap to see one thing that could help.",
                "/forecast",
            )
        if consistency >= 80:
            notif.create_once(
                user,
                NotificationKind.MILESTONE,
                "milestone:consistency80",
                "Consistency Score above 80",
                "You keep showing up. That's what builds lasting habits.",
                "/dashboard",
            )
    return AnalysisStatus(analysis["status"])


def mark_intervention(user: User, log_day: str, acted_on: bool) -> bool:
    ref = logs_col(user.uid).document(log_day)
    snap = ref.get()
    if not snap.exists or not (snap.to_dict() or {}).get("intervention"):
        return False
    ref.update({"intervention.acted_on": acted_on})
    return True
