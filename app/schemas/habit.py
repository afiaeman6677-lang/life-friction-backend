from pydantic import BaseModel

from app.domain.enums import HabitKind, HabitStatus


class CatalogueHabitOut(BaseModel):
    id: str  # catalogue code, e.g. "late_phone"
    name: str
    kind: HabitKind
    description: str
    icon: str
    tracked: bool


class HabitOut(BaseModel):
    id: str  # catalogue code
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
    habit_id: str


class CheckIn(BaseModel):
    """status null = clear today's record (back to "not recorded")."""

    status: HabitStatus | None
