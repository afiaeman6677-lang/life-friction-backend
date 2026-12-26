from typing import Self

from pydantic import BaseModel, model_validator

from app.domain.enums import HabitKind, HabitStatus


class CatalogueHabitOut(BaseModel):
    id: str  # catalogue code, e.g. "late_phone"
    name: str
    kind: HabitKind
    description: str
    icon: str
    tracked: bool


class HabitOut(BaseModel):
    id: str  # catalogue code, or "own_..." for a habit the student wrote
    name: str
    kind: HabitKind
    description: str
    icon: str
    today_status: HabitStatus | None
    today_source: str | None
    statement: str  # data-backed statement (FR-24)


class HabitsOut(BaseModel):
    positive: list[HabitOut]
    negative: list[HabitOut]
    resistency: int | None
    ai_insight: str
    max_per_kind: int


class AddHabitIn(BaseModel):
    """Either `habit_id` (a suggested habit) or `name` + `kind` (the student's own habit)."""

    habit_id: str | None = None
    name: str | None = None  # length is checked in the service, so the student gets a clear message
    kind: HabitKind | None = None

    @model_validator(mode="after")
    def _one_way_to_add(self) -> Self:
        own = self.name is not None and self.kind is not None
        if self.habit_id is None and not own:
            raise ValueError("Send habit_id, or name and kind.")
        if self.habit_id is not None and (self.name is not None or self.kind is not None):
            raise ValueError("Send either habit_id, or name and kind, not both.")
        return self


class CheckIn(BaseModel):
    """status null = clear today's record (back to "not recorded")."""

    status: HabitStatus | None
