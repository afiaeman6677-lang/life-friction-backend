"""Consistency Score (BR-05, Algorithm 9) and Resistency Score (BR-06, Algorithm 10). No ML involved.

Both are recomputed deterministically from stored logs / habit checks, so a missed day needs no
scheduled job: it is applied the moment the day is over.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta

from app.core.config import settings
from app.domain.enums import HabitKind, HabitStatus


def hs_step(hs: float, logged: bool, decay: float, growth: float) -> float:
    """HS(t+1) = HS(t) - HS(t)*HDP + (1 - HS(t)) * Log(t) * HGP, clamped to [0, 1]."""
    nxt = hs - hs * decay + (1 - hs) * (1.0 if logged else 0.0) * growth
    return min(1.0, max(0.0, nxt))


@dataclass(frozen=True)
class ConsistencyPoint:
    day: date
    habit_strength: float
    score: int


def consistency_series(
    log_dates: Iterable[date],
    start: date,
    today: date,
    *,
    hs0: float | None = None,
    decay: float | None = None,
    growth: float | None = None,
) -> list[ConsistencyPoint]:
    """One point per finished day from `start`, plus today only if today is already logged.

    Today without a log is *not* penalised yet: the day isn't over (FR-25: missed day processed at 00:05).
    """
    hs = settings.hs_initial if hs0 is None else hs0
    decay = settings.hs_decay if decay is None else decay
    growth = settings.hs_growth if growth is None else growth
    logged = set(log_dates)
    out: list[ConsistencyPoint] = []
    d = start
    while d <= today:
        if d == today and d not in logged:
            break
        hs = hs_step(hs, d in logged, decay, growth)
        out.append(ConsistencyPoint(d, round(hs, 6), round(hs * 100)))
        d += timedelta(days=1)
    return out


def current_consistency(log_dates: Iterable[date], start: date, today: date) -> tuple[float, int]:
    """Return (habit_strength, score 0-100) as of today."""
    series = consistency_series(log_dates, start, today)
    if not series:
        hs = settings.hs_initial
        return hs, round(hs * 100)
    last = series[-1]
    return last.habit_strength, last.score


def projected_consistency(hs: float) -> int:
    """Next-day projection assuming the student logs (FR-16)."""
    return round(hs_step(hs, True, settings.hs_decay, settings.hs_growth) * 100)


@dataclass(frozen=True)
class HabitObservation:
    kind: HabitKind
    status: HabitStatus


def resistency_score(observations: Iterable[HabitObservation]) -> int | None:
    """Resisted negative-habit observations / all recorded negative-habit observations x 100.

    Unrecorded days are excluded (no row = no observation). Returns None when nothing is recorded
    (Algorithm 10 step 18: "score unavailable" instead of a fabricated 0).
    """
    eligible = resisted = 0
    for o in observations:
        if o.kind != HabitKind.NEGATIVE or o.status not in (HabitStatus.RESISTED, HabitStatus.FELL):
            continue
        eligible += 1
        if o.status == HabitStatus.RESISTED:
            resisted += 1
    if eligible == 0:
        return None
    return round(resisted / eligible * 100)
