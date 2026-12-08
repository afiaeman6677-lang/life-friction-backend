"""Domain vocabularies. String values are the exact labels shown in the UI (frontend/CLAUDE.md)."""

from enum import StrEnum


class Stress(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Workload(StrEnum):
    LIGHT = "Light"
    MODERATE = "Moderate"
    HEAVY = "Heavy"


class Mood(StrEnum):
    GOOD = "Good"
    NEUTRAL = "Neutral"
    LOW = "Low"


class Progress(StrEnum):
    NOTHING = "Nothing started"
    PARTIAL = "Partially done"
    MOST = "Most tasks done"


class Level(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Friction(StrEnum):
    """The four friction classes predicted by XGBoost (SRS FR-12)."""

    FATIGUE = "Fatigue"
    DISTRACTION = "Distraction"
    LOW_MOTIVATION = "Low Motivation"
    COGNITIVE_OVERLOAD = "Cognitive Overload"


class FrictionOutcome(StrEnum):
    """The student's own answer to "What got in your way yesterday?" (a retraining label)."""

    FATIGUE = "Fatigue"
    DISTRACTION = "Distraction"
    LOW_MOTIVATION = "Low Motivation"
    COGNITIVE_OVERLOAD = "Cognitive Overload"
    NONE = "None"  # "Nothing really"


class TimeBucket(StrEnum):
    MORNING = "Morning"
    AFTERNOON = "Afternoon"
    NIGHT = "Night"


class RiskLevel(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class HabitKind(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class HabitStatus(StrEnum):
    """FR-08 / Table 4.3. Positive habits: done/fell. Negative habits: resisted/fell. No row = not recorded."""

    DONE = "done"
    RESISTED = "resisted"
    FELL = "fell"


class TokenPurpose(StrEnum):
    VERIFY = "verify"
    RESET = "reset"
    REFRESH = "refresh"


class AnalysisStatus(StrEnum):
    OK = "ok"  # all three models + SHAP succeeded
    PARTIAL = "partial"  # some components unavailable
    UNAVAILABLE = "unavailable"  # models not loaded / failed; will be retried (FR-12)


class ChatSender(StrEnum):
    USER = "user"
    COACH = "coach"


class ChatMode(StrEnum):
    VENT = "vent"
    COACH = "coach"


class NotificationKind(StrEnum):
    REMINDER = "reminder"
    ALERT = "alert"
    INTERVENTION = "intervention"
    MILESTONE = "milestone"
    REPORT = "report"


def level_from_score(score: float) -> Level:
    """BR-04: 0-40 Low, 41-70 Medium, 71-100 High."""
    if score <= 40:
        return Level.LOW
    if score <= 70:
        return Level.MEDIUM
    return Level.HIGH
