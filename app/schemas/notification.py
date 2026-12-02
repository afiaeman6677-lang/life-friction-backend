from datetime import datetime

from pydantic import BaseModel, Field

from app.domain.enums import NotificationKind


class NotificationOut(BaseModel):
    id: str
    kind: NotificationKind
    title: str
    body: str
    href: str
    created_at: datetime
    read: bool


class MarkReadIn(BaseModel):
    ids: list[str] = Field(max_length=200)


class ActedIn(BaseModel):
    acted_on: bool
