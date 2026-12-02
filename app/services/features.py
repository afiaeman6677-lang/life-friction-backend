"""Historical behavioral features (FR-10, Algorithm 2) and procrastination risk (FR-15, BR-15, BR-16).

Pure functions over plain data so they are unit-testable and reusable by retraining scripts.

v1 note (CON-8): these features are NOT model inputs. They drive the procrastination-risk rule,
JITAI and dashboard insights. They become model inputs only after retraining (Table 4.10 stage 6).
"""

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from statistics import mean

from app.domain.enums import Mood, Progress, RiskLevel, Workload

FEATURE_DEFINITION_VERSION = "1.0"

ROUTINE_MIN_PRIOR_LOGS = 5  # BR-16
ROUTINE_WINDOW_LOGS = 14
ROUTINE_THRESHOLD_MIN = 180
MINUTES_PER_DAY = 1440


@dataclass(frozen=True)
class LogPoint:
    """The subset of a DailyLog the feature engine needs."""

    log_date: date
    sleep_hours: float
    mood: Mood
    workload: Workload
    progress: Progress
    local_minutes: int


@dataclass
class Features:
    sleep_avg_7day: float | None
    consecutive_low_mood: int
    skipped_log_days: int
    consecutive_low_progress: int
    repeated_not_started: int
    workload_high_progress_low: bool
    routine_disruption_flag: bool | None
    log_consistency_rate: float | None
    procrastination_risk: RiskLevel = RiskLevel.LOW
    active_risk_signals: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _circular_distance(a: int, b: int) -> int:
    d = abs(a - b) % MINUTES_PER_DAY
    return min(d, MINUTES_PER_DAY - d)


def circular_medoid(minutes: list[int]) -> int:
    """Median-like 'usual time' that handles midnight wrap-around (e.g. 23:30 and 00:30)."""
    return min(minutes, key=lambda m: sum(_circular_distance(m, o) for o in minutes))


def _consecutive_days(by_date: dict[date, LogPoint], today: date, pred) -> int:  # type: ignore[no-untyped-def]
    """Count consecutive calendar days ending today where a log exists and pred(log) holds."""
    n = 0
    d = today
    while (lp := by_date.get(d)) is not None and pred(lp):
        n += 1
        d -= timedelta(days=1)
    return n


def compute_features(history: list[LogPoint], today: date, eligible_from: date) -> Features:
    """`history` = the student's logs up to and including `today` (any order).

    `eligible_from` = first day the student could have logged (account creation, local date);
    days before it never count as skipped (Algorithm 2 step 4).
    """
    logs = sorted((lp for lp in history if lp.log_date <= today), key=lambda lp: lp.log_date)
    by_date = {lp.log_date: lp for lp in logs}
    current = by_date.get(today)

    last7 = [lp for lp in logs if lp.log_date > today - timedelta(days=7)]
    sleep_avg = round(mean(lp.sleep_hours for lp in last7), 2) if last7 else None

    # Skipped days: the 7 days before today, excluding days before eligibility.
    skipped = sum(1 for i in range(1, 8) if (d := today - timedelta(days=i)) >= eligible_from and d not in by_date)

    last5 = logs[-5:]
    repeated_not_started = sum(1 for lp in last5 if lp.progress == Progress.NOTHING)

    routine: bool | None = None
    prior = [lp for lp in logs if lp.log_date < today][-ROUTINE_WINDOW_LOGS:]
    if current is not None and len(prior) >= ROUTINE_MIN_PRIOR_LOGS:
        usual = circular_medoid([lp.local_minutes for lp in prior])
        routine = _circular_distance(current.local_minutes, usual) > ROUTINE_THRESHOLD_MIN

    window_start = max(eligible_from, today - timedelta(days=29))
    eligible_days = (today - window_start).days + 1
    rate = (
        round(sum(1 for d in by_date if window_start <= d <= today) / eligible_days, 3) if eligible_days > 0 else None
    )

    f = Features(
        sleep_avg_7day=sleep_avg,
        consecutive_low_mood=_consecutive_days(by_date, today, lambda lp: lp.mood == Mood.LOW),
        skipped_log_days=skipped,
        consecutive_low_progress=_consecutive_days(by_date, today, lambda lp: lp.progress != Progress.MOST),
        repeated_not_started=repeated_not_started,
        workload_high_progress_low=bool(
            current and current.workload == Workload.HEAVY and current.progress == Progress.NOTHING
        ),
        routine_disruption_flag=routine,
        log_consistency_rate=rate,
    )
    f.procrastination_risk, f.active_risk_signals = procrastination_risk(f)
    return f


def procrastination_risk(f: Features) -> tuple[RiskLevel, list[str]]:
    """BR-15: High if >=3 signals active, Medium if 2, Low otherwise."""
    signals = {
        "skipped_logs": f.skipped_log_days >= 2,
        "repeated_not_started": f.repeated_not_started >= 2,
        "consecutive_low_progress": f.consecutive_low_progress >= 3,
        "workload_high_progress_low": f.workload_high_progress_low,
        "routine_disruption": f.routine_disruption_flag is True,
    }
    active = [k for k, v in signals.items() if v]
    level = RiskLevel.HIGH if len(active) >= 3 else RiskLevel.MEDIUM if len(active) == 2 else RiskLevel.LOW
    return level, active


WARNING_TEXT = {
    "skipped_logs": "{skipped} missed check-ins in the last week",
    "repeated_not_started": 'Tasks "not started" on {not_started} of your last 5 check-ins',
    "consecutive_low_progress": "Progress has been low for {low_progress} days in a row",
    "workload_high_progress_low": "Heavy workload today but nothing started yet",
    "routine_disruption": "You checked in at a very different time than usual",
}


def warning_texts(f: Features) -> list[str]:
    """Supportive, non-diagnostic warning sentences for matched signals (Algorithm 11)."""
    out = [
        WARNING_TEXT[s].format(
            skipped=f.skipped_log_days,
            not_started=f.repeated_not_started,
            low_progress=f.consecutive_low_progress,
        )
        for s in f.active_risk_signals
    ]
    if f.sleep_avg_7day is not None and f.sleep_avg_7day < 6:
        out.append(f"Sleep has averaged {f.sleep_avg_7day:g} hrs this week")
    if f.consecutive_low_mood >= 3:
        out.append(f"Low mood for {f.consecutive_low_mood} days in a row")
    return out
