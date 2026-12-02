from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import settings
from app.core.messages import MSG

# Option ids sent by the frontend onboarding screens (frontend/src/app/onboarding/page.tsx).
BEHAVIOR_TYPES = {"distracted", "overthinker", "low-motivation", "tired", "last-minute"}
FRICTION_FACTORS = {"tired", "distracted", "confused", "no-motivation", "environment", "other"}
MAX_GOALS = 5


def _unique(values: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for v in values:
        seen.setdefault(v, None)
    return list(seen)


class ProfileIn(BaseModel):
    behavior_types: list[str]
    friction_factors: list[str]
    other_factor: str | None = Field(default=None, max_length=200)
    goals: list[str]
    commitment_accepted: bool = False

    @field_validator("behavior_types")
    @classmethod
    def _types(cls, v: list[str]) -> list[str]:
        v = _unique(v)
        if not v:
            raise ValueError(MSG["MSG-09"])
        if len(v) > settings.max_behavior_types:
            raise ValueError(MSG["MAX_BEHAVIOR_TYPES"])
        if bad := [t for t in v if t not in BEHAVIOR_TYPES]:
            raise ValueError(f"Unknown behavior type: {bad[0]}")
        return v

    @field_validator("friction_factors")
    @classmethod
    def _factors(cls, v: list[str]) -> list[str]:
        v = _unique(v)
        if not v:
            raise ValueError(MSG["MSG-09"])
        if bad := [f for f in v if f not in FRICTION_FACTORS]:
            raise ValueError(f"Unknown friction factor: {bad[0]}")
        return v

    @field_validator("goals")
    @classmethod
    def _goals(cls, v: list[str]) -> list[str]:
        v = _unique([g.strip() for g in v if g and g.strip()])
        if not v:
            raise ValueError(MSG["NO_GOAL"])
        if len(v) > MAX_GOALS:
            raise ValueError(f"You can add up to {MAX_GOALS} goals.")
        if any(len(g) > 200 for g in v):
            raise ValueError("Each goal must be 200 characters or fewer.")
        return v

    @model_validator(mode="after")
    def _other(self) -> "ProfileIn":
        if "other" in self.friction_factors:
            if not (self.other_factor and self.other_factor.strip()):
                raise ValueError(MSG["OTHER_EMPTY"])
            self.other_factor = self.other_factor.strip()
        else:
            self.other_factor = None
        return self


class ProfileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    behavior_types: list[str]
    friction_factors: list[str]
    other_factor: str | None
    goals: list[str]
    commitment_accepted: bool
    completed_at: datetime | None
