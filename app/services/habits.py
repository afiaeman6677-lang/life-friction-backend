"""Habits & Resistency (FR-08, FR-24, BR-06, BR-07, UC-08) on Firestore.

The approved catalogue lives in code (CATALOGUE). Habits a student writes get an "own_..." code and keep
their name + kind in their document. Tracked habits are users/{uid}/habits/{code};
daily ticks are users/{uid}/habit_checks/{date}.checks.{code}.
"""

from collections.abc import Callable, Iterable
from datetime import date, timedelta
from statistics import mean
from typing import Any
from uuid import uuid4

from google.cloud.firestore import DELETE_FIELD, FieldFilter

from app.core.config import settings
from app.core.errors import bad_request, not_found
from app.core.firebase import get_db
from app.core.messages import MSG
from app.core.timeutil import local_today, utcnow
from app.db.firestore import LogDoc, User, checks_col, day_id, habits_col, logs_col
from app.domain.enums import HabitKind, HabitStatus, Progress
from app.services.scores import HabitObservation, resistency_score

# Approved catalogue. Placeholder until the final list from the student survey + psychologist (open item).
CATALOGUE: list[dict[str, Any]] = [
    {
        "code": "morning_study",
        "name": "Morning Study Sessions",
        "kind": HabitKind.POSITIVE,
        "icon": "sun",
        "description": "Strong correlation with high focus levels",
        "is_default": True,
    },
    {
        "code": "task_completion",
        "name": "Task Completion Consistency",
        "kind": HabitKind.POSITIVE,
        "icon": "clipboard",
        "description": "Linked to higher weekly productivity stability",
        "is_default": True,
        "inference_rule": "progress_most_done",
    },
    {
        "code": "regular_routine",
        "name": "Regular Study Routine",
        "kind": HabitKind.POSITIVE,
        "icon": "calendar",
        "description": "Improves long-term consistency",
        "is_default": True,
    },
    {
        "code": "low_distraction",
        "name": "Low Distraction Periods",
        "kind": HabitKind.POSITIVE,
        "icon": "mic-off",
        "description": "Best performance during quiet environments",
        "is_default": True,
    },
    {
        "code": "regular_breaks",
        "name": "Short Breaks Between Sessions",
        "kind": HabitKind.POSITIVE,
        "icon": "coffee",
        "description": "Helps keep focus steady across long study days",
    },
    {
        "code": "late_phone",
        "name": "Late Night Phone Usage",
        "kind": HabitKind.NEGATIVE,
        "icon": "phone",
        "description": "Strongly linked to reduced focus quality",
        "is_default": True,
    },
    {
        "code": "low_sleep",
        "name": "Low Sleep Routine",
        "kind": HabitKind.NEGATIVE,
        "icon": "moon",
        "description": "Decreases attention and cognitive speed",
        "is_default": True,
        "inference_rule": "sleep_over_6_resisted",
    },
    {
        "code": "irregular_pattern",
        "name": "Irregular Study Pattern",
        "kind": HabitKind.NEGATIVE,
        "icon": "shuffle",
        "description": "Reduces consistency score stability",
        "is_default": True,
    },
    {
        "code": "fatigue_spikes",
        "name": "Mental Fatigue Spikes",
        "kind": HabitKind.NEGATIVE,
        "icon": "brain",
        "description": "Leads to early session drop-off",
        "is_default": True,
    },
    {
        "code": "skipping_breaks",
        "name": "Skipping Breaks",
        "kind": HabitKind.NEGATIVE,
        "icon": "alert",
        "description": "Linked to faster mental fatigue",
        "inference_rule": "progress_most_resisted",
    },
]
BY_CODE: dict[str, dict[str, Any]] = {h["code"]: h for h in CATALOGUE}

# FR-08 inference rules: (log fields) -> status, or None = leave unrecorded.
INFERENCE_RULES: dict[str, Callable[[dict[str, Any]], HabitStatus | None]] = {
    "sleep_over_6_resisted": lambda lg: HabitStatus.RESISTED if lg["sleep_hours"] > 6 else HabitStatus.FELL,
    "progress_most_resisted": lambda lg: HabitStatus.RESISTED if lg["progress"] == Progress.MOST else None,
    "progress_most_done": lambda lg: HabitStatus.DONE if lg["progress"] == Progress.MOST else None,
}

ALLOWED_STATUS = {
    HabitKind.POSITIVE: {HabitStatus.DONE, HabitStatus.FELL},
    HabitKind.NEGATIVE: {HabitStatus.RESISTED, HabitStatus.FELL},
}
MAX_OWN_NAME_LENGTH = 60  # same limit as the input on the Habits page
MIN_LOGS_FOR_STATEMENTS = 7  # BR-03
MIN_OBS_PER_GROUP = 3
STATEMENT_WINDOW_DAYS = 90


Defs = dict[str, dict[str, Any]]


def _load(user: User) -> tuple[Defs, list[str]]:
    """Definitions of every habit this student can have (catalogue + own, removed ones included so their
    history still counts), and the codes tracked now, oldest first."""
    docs = {s.id: (s.to_dict() or {}) for s in habits_col(user.uid).stream()}
    defs = dict(BY_CODE)
    for code, d in docs.items():
        if d.get("is_own"):
            defs[code] = {
                "code": code,
                "name": d["name"],
                "kind": HabitKind(d["kind"]),
                "icon": "sparkles",
                "description": MSG["OWN_HABIT_DESCRIPTION"],
            }
    active = [(c, d) for c, d in docs.items() if d.get("is_active") and c in defs]
    return defs, [c for c, _ in sorted(active, key=lambda r: (r[1].get("created_at"), r[0]))]


def add_default_habits(user: User) -> None:
    today = day_id(local_today(user.timezone))
    batch = get_db().batch()
    now = utcnow()
    for h in CATALOGUE:
        if h.get("is_default"):
            batch.set(
                habits_col(user.uid).document(h["code"]),
                {"code": h["code"], "is_active": True, "added_on": today, "removed_on": None, "created_at": now},
            )
    batch.commit()


def active_codes(user: User) -> list[str]:
    return _load(user)[1]


def _active_count(defs: Defs, codes: Iterable[str], kind: HabitKind) -> int:
    return sum(1 for c in codes if defs[c]["kind"] == kind)


def add_own_habit(user: User, name: str, kind: HabitKind) -> None:
    """Track a habit the student typed. A name they already have (or a suggested one) reuses that habit."""
    name = " ".join(name.split())
    if not name:
        raise bad_request("habit_name_empty", MSG["HABIT_NAME_EMPTY"])
    if len(name) > MAX_OWN_NAME_LENGTH:
        raise bad_request("habit_name_too_long", MSG["HABIT_NAME_TOO_LONG"])
    defs, active = _load(user)
    same = next((c for c, h in defs.items() if h["kind"] == kind and h["name"].casefold() == name.casefold()), None)
    if same is not None:
        add_habit(user, same)
        return
    if _active_count(defs, active, kind) >= settings.max_habits_per_kind:
        raise bad_request("habit_limit", MSG["MSG-14"])
    code = f"own_{uuid4().hex}"
    habits_col(user.uid).document(code).set(
        {
            "code": code,
            "is_own": True,
            "name": name,
            "kind": kind.value,
            "is_active": True,
            "added_on": day_id(local_today(user.timezone)),
            "removed_on": None,
            "created_at": utcnow(),
        }
    )


def add_habit(user: User, code: str) -> None:
    defs, active = _load(user)
    habit = defs.get(code)
    if habit is None:
        raise not_found()
    if code in active:
        raise bad_request("habit_already_tracked", MSG["HABIT_ALREADY_TRACKED"])
    if _active_count(defs, active, habit["kind"]) >= settings.max_habits_per_kind:
        raise bad_request("habit_limit", MSG["MSG-14"])
    ref = habits_col(user.uid).document(code)
    today = day_id(local_today(user.timezone))
    if ref.get().exists:  # re-adding keeps the history
        ref.update({"is_active": True, "removed_on": None})
    else:
        ref.set({"code": code, "is_active": True, "added_on": today, "removed_on": None, "created_at": utcnow()})


def remove_habit(user: User, code: str) -> None:
    defs, active = _load(user)
    if code not in active:
        raise not_found()
    if defs[code]["kind"] == HabitKind.NEGATIVE and _active_count(defs, active, HabitKind.NEGATIVE) <= 1:
        raise bad_request("keep_one_negative", MSG["KEEP_ONE_NEGATIVE"])
    habits_col(user.uid).document(code).update({"is_active": False, "removed_on": day_id(local_today(user.timezone))})


def set_check(user: User, code: str, status: HabitStatus | None) -> None:
    """Record today's status (past days are read-only). None clears it back to "not recorded"."""
    defs, active = _load(user)
    if code not in active:
        raise not_found()
    kind = defs[code]["kind"]
    if status is not None and status not in ALLOWED_STATUS[kind]:
        allowed = ", ".join(sorted(s.value for s in ALLOWED_STATUS[kind]))
        raise bad_request("invalid_status", f"Use one of: {allowed}.")
    ref = checks_col(user.uid).document(day_id(local_today(user.timezone)))
    if status is None:
        if ref.get().exists:
            ref.update({f"checks.{code}": DELETE_FIELD})
    else:
        ref.set({"checks": {code: {"status": status.value, "source": "user", "updated_at": utcnow()}}}, merge=True)


def apply_inference_rules(user: User, log_date: date, log: dict[str, Any]) -> None:
    """FR-08: fill habits that have an inference rule. Never overwrites the student's own tick."""
    ref = checks_col(user.uid).document(day_id(log_date))
    existing = ((ref.get().to_dict() or {}).get("checks")) or {}
    updates: dict[str, Any] = {}
    for code in active_codes(user):
        rule = INFERENCE_RULES.get(BY_CODE.get(code, {}).get("inference_rule") or "")
        if rule is None:
            continue
        current = existing.get(code)
        if current and current.get("source") == "user":
            continue
        status = rule(log)
        if status is None:
            if current is not None:  # stale auto value from an earlier edit of today's log
                updates[f"checks.{code}"] = DELETE_FIELD
        else:
            updates[f"checks.{code}"] = {"status": status.value, "source": "auto", "updated_at": utcnow()}
    if not updates:
        return
    if not ref.get().exists:
        ref.set({"checks": {}})
    ref.update(updates)


def _all_checks(user: User) -> dict[str, dict[str, dict[str, Any]]]:
    return {s.id: ((s.to_dict() or {}).get("checks") or {}) for s in checks_col(user.uid).stream()}


def user_resistency(user: User) -> int | None:
    return _resistency(_load(user)[0], _all_checks(user))


def _resistency(defs: Defs, checks: dict[str, dict[str, dict[str, Any]]]) -> int | None:
    return resistency_score(
        HabitObservation(defs[code]["kind"], HabitStatus(c["status"]))
        for day in checks.values()
        for code, c in day.items()
        if code in defs
    )


def _impact_statements(user: User, defs: Defs, codes: list[str], checks: dict) -> tuple[dict[str, str], str]:
    """Data-backed statement per habit + an overall insight (FR-24). Association, not causation."""
    since = day_id(local_today(user.timezone) - timedelta(days=STATEMENT_WINDOW_DAYS))
    pct_by_day: dict[str, int] = {}
    for snap in logs_col(user.uid).where(filter=FieldFilter("log_date", ">=", since)).stream():
        pct = LogDoc.from_snapshot(snap).pct("productivity")
        if pct is not None:
            pct_by_day[snap.id] = pct
    if len(pct_by_day) < MIN_LOGS_FOR_STATEMENTS:
        return {c: MSG["HABIT_LEARNING"] for c in codes}, MSG["HABIT_LEARNING"]

    statements = {c: defs[c]["description"] for c in codes}
    best: tuple[float, str] | None = None
    good = {HabitStatus.DONE.value, HabitStatus.RESISTED.value}
    for code in codes:
        with_ = [
            pct_by_day[d] for d, day in checks.items() if d in pct_by_day and day.get(code, {}).get("status") in good
        ]
        without = [
            pct_by_day[d] for d, day in checks.items() if d in pct_by_day and day.get(code, {}).get("status") == "fell"
        ]
        if len(with_) < MIN_OBS_PER_GROUP or len(without) < MIN_OBS_PER_GROUP:
            continue
        a, b = round(mean(with_)), round(mean(without))
        verb = "did" if defs[code]["kind"] == HabitKind.POSITIVE else "resisted"
        statements[code] = f"On days you {verb} this, your productivity averaged {a} vs {b} on other days."
        if best is None or abs(a - b) > best[0]:
            best = (abs(a - b), defs[code]["name"])
    insight = (
        f"Your productivity is most associated with: {best[1]}."
        if best
        else "Keep ticking your habits, insights appear once there's enough history for each one."
    )
    return statements, insight


def list_habits(user: User) -> dict[str, Any]:
    defs, codes = _load(user)
    checks = _all_checks(user)
    today = checks.get(day_id(local_today(user.timezone)), {})
    statements, insight = _impact_statements(user, defs, codes, checks)
    out: dict[str, list] = {"positive": [], "negative": []}
    for code in codes:
        h, chk = defs[code], today.get(code)
        out[HabitKind(h["kind"]).value].append(
            {
                "id": code,
                "name": h["name"],
                "kind": h["kind"],
                "description": h["description"],
                "icon": h["icon"],
                "today_status": chk["status"] if chk else None,
                "today_source": chk["source"] if chk else None,
                "statement": statements[code],
            }
        )
    return {
        **out,
        "resistency": _resistency(defs, checks),
        "ai_insight": insight,
        "max_per_kind": settings.max_habits_per_kind,
    }


def catalogue(user: User) -> list[dict[str, Any]]:
    tracked = set(active_codes(user))
    return [
        {
            "id": h["code"],
            "name": h["name"],
            "kind": h["kind"],
            "description": h["description"],
            "icon": h["icon"],
            "tracked": h["code"] in tracked,
        }
        for h in sorted(CATALOGUE, key=lambda h: (h["kind"], h["code"]))
    ]
