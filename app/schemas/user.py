from pydantic import BaseModel, Field, field_validator

from app.core.timeutil import is_valid_timezone


class UserOut(BaseModel):
    id: str
    email: str
    full_name: str
    timezone: str
    language: str
    notifications_enabled: bool
    retraining_consent: bool
    is_verified: bool
    onboarded: bool


class MeOut(UserOut):
    next: str  # "onboarding" | "check_in" | "dashboard" (FR-02 routing after login)


class UserUpdateIn(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=100)
    timezone: str | None = None
    language: str | None = Field(default=None, pattern="^(en)$")  # English only in v1 (UI-6)
    notifications_enabled: bool | None = None
    retraining_consent: bool | None = None

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str | None) -> str | None:
        if v is not None and not is_valid_timezone(v):
            raise ValueError("Unknown time zone.")
        return v

    @field_validator("full_name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("This field is required.")
        return v


class MessageOut(BaseModel):
    message: str
