"""Turn SHAP contributions into plain-language Top Driver / Top Affector text (FR-14, Algorithm 6 step 11).

Wording describes association, never causation, and never exposes internal feature names.
"""

from dataclasses import dataclass

from app.domain.enums import Friction, Mood, Progress, Stress, Workload

# Contributions smaller than this (in "expected level" units, range ~ -2..2) are treated as noise.
SIGNIFICANCE = 0.02


@dataclass(frozen=True)
class LogContext:
    sleep_hours: float
    stress: Stress
    workload: Workload
    progress: Progress
    friction: Friction | None
    sleep_avg_7day: float | None = None
    mood: Mood | None = None


# Each phrase must stay true to the student's actual value. When the SHAP direction and the value
# don't make a natural sentence (e.g. 4.5 h sleep pushing focus *up*), fall back to a neutral label
# rather than an inaccurate one like "well-rested".


def _sleep(ctx: LogContext, positive: bool) -> str:
    h = ctx.sleep_hours
    if positive and 7 <= h <= 9:
        return f"Well-rested, {h:g} hrs of sleep"
    if not positive and h < 7:
        if ctx.sleep_avg_7day is not None and ctx.sleep_avg_7day < 6.5:
            return f"Poor sleep, {ctx.sleep_avg_7day:g} hrs average this week"
        return f"Short sleep, {h:g} hrs last night"
    if not positive and h > 9:
        return f"Oversleeping, {h:g} hrs last night"
    return f"Your sleep ({h:g} hrs)"


def _stress(ctx: LogContext, positive: bool) -> str:
    if positive and ctx.stress == Stress.LOW:
        return "Low stress today"
    if not positive and ctx.stress == Stress.HIGH:
        return "High stress levels"
    return f"Your stress level ({ctx.stress.value.lower()})"


_WORKLOAD_POS = {
    Workload.LIGHT: "A light, manageable workload",
    Workload.MODERATE: "A balanced workload",
    Workload.HEAVY: "Plenty of planned study time",
}
_WORKLOAD_NEG = {Workload.LIGHT: "Very little study planned today", Workload.HEAVY: "A heavy workload"}


def _workload(ctx: LogContext, positive: bool) -> str:
    if positive:
        return _WORKLOAD_POS[ctx.workload]
    return _WORKLOAD_NEG.get(ctx.workload, f"Your workload ({ctx.workload.value.lower()})")


_PROGRESS_POS = {Progress.MOST: "Strong task progress", Progress.PARTIAL: "Steady task progress"}
_PROGRESS_NEG = {Progress.NOTHING: "Tasks not started yet", Progress.PARTIAL: "Tasks only partly done"}


def _progress(ctx: LogContext, positive: bool) -> str:
    table = _PROGRESS_POS if positive else _PROGRESS_NEG
    return table.get(ctx.progress, f"Your task progress ({ctx.progress.value.lower()})")


def _friction(ctx: LogContext, positive: bool) -> str:
    name = ctx.friction.value.lower() if ctx.friction else "friction"
    return f"Today's friction pattern ({name})" if positive else f"Signs of {name}"


def _mood(ctx: LogContext, positive: bool) -> str:
    if ctx.mood is None:
        return "Your mood today"
    if positive and ctx.mood == Mood.GOOD:
        return "A good mood today"
    if not positive and ctx.mood == Mood.LOW:
        return "A low mood today"
    return f"Your mood ({ctx.mood.value.lower()})"


_TEXT = {
    "sleep_hours": _sleep,
    "stress": _stress,
    "workload": _workload,
    "progress": _progress,
    "mood": _mood,
    "friction": _friction,
}


def top_factors(contributions: dict[str, float], ctx: LogContext) -> dict:
    """Return {"top_driver", "top_affector", "ranked", "message"} for one target."""
    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    best = max(contributions.items(), key=lambda kv: kv[1], default=None)
    worst = min(contributions.items(), key=lambda kv: kv[1], default=None)

    def item(feature: str, value: float, positive: bool) -> dict:
        return {"feature": feature, "value": round(value, 4), "text": _TEXT[feature](ctx, positive)}

    driver = item(*best, True) if best and best[1] > SIGNIFICANCE else None
    affector = item(*worst, False) if worst and worst[1] < -SIGNIFICANCE else None
    return {
        "top_driver": driver,
        "top_affector": affector,
        "ranked": [{"feature": f, "value": round(v, 4), "rank": i + 1} for i, (f, v) in enumerate(ranked)],
        "message": None if (driver or affector) else "Your inputs were balanced today, no single factor stood out.",
    }
