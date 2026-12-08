from datetime import datetime

from pydantic import BaseModel, field_validator, model_validator

from app.core.config import settings
from app.core.messages import MSG
from app.domain.enums import FrictionOutcome, Level, Mood, Progress, Stress, TimeBucket, Workload


class OutcomeIn(BaseModel):
    """The student's own rating of YESTERDAY: ground-truth labels for retraining the models.

    Asked in today's check-in (next-day recall) and stored on yesterday's log, next to the inputs
    and the prediction made that day. Every question is optional, but an empty block is rejected.
    """

    productivity: Level | None = None
    focus: Level | None = None
    friction: FrictionOutcome | None = None

    @model_validator(mode="after")
    def _something_answered(self) -> "OutcomeIn":
        if not any((self.productivity, self.focus, self.friction)):
            raise ValueError(MSG["OUTCOME_EMPTY"])
        return self


class OutcomeOut(BaseModel):
    productivity: Level | None = None
    focus: Level | None = None
    friction: FrictionOutcome | None = None
    recorded_at: datetime


class OutcomePromptOut(BaseModel):
    """Which day the "How did yesterday go?" question is about. log_date is None when yesterday
    has no check-in (no inputs to pair a label with), so the frontend hides the question."""

    log_date: str | None
    outcome: OutcomeOut | None = None


class DailyLogIn(BaseModel):
    """FR-07. All fields optional at parse time so a missing answer returns MSG-10, not a generic error."""

    sleep_hours: float | None = None
    stress: Stress | None = None
    workload: Workload | None = None
    mood: Mood | None = None
    progress: Progress | None = None
    yesterday: OutcomeIn | None = None  # optional retraining labels for yesterday's log

    @model_validator(mode="after")
    def _all_answered(self) -> "DailyLogIn":
        if None in (self.sleep_hours, self.stress, self.workload, self.mood, self.progress):
            raise ValueError(MSG["MSG-10"])
        return self

    @field_validator("sleep_hours")
    @classmethod
    def _sleep(cls, v: float | None) -> float | None:
        if v is None:
            return v
        if not (settings.sleep_min <= v <= settings.sleep_max) or (v * 2) != int(v * 2):
            raise ValueError(MSG["SLEEP_RANGE"])  # slider: 4-10 h in 0.5 h steps
        return float(v)


class DailyLogOut(BaseModel):
    log_date: str
    sleep_hours: float
    stress: Stress
    workload: Workload
    mood: Mood
    progress: Progress
    time_bucket: TimeBucket
    created_at: datetime
    updated_at: datetime
    outcome: OutcomeOut | None = None  # the student's next-day rating of this day, if given
