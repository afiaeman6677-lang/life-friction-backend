from datetime import datetime

from pydantic import BaseModel, field_validator, model_validator

from app.core.config import settings
from app.core.messages import MSG
from app.domain.enums import Mood, Progress, Stress, TimeBucket, Workload


class DailyLogIn(BaseModel):
    """FR-07. All fields optional at parse time so a missing answer returns MSG-10, not a generic error."""

    sleep_hours: float | None = None
    stress: Stress | None = None
    workload: Workload | None = None
    mood: Mood | None = None
    progress: Progress | None = None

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
