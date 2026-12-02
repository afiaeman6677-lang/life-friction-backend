from datetime import datetime

from pydantic import BaseModel, field_validator

from app.core.config import settings
from app.core.messages import MSG
from app.domain.enums import ChatMode, ChatSender


class CoachMessageIn(BaseModel):
    message: str
    mode: ChatMode = ChatMode.VENT

    @field_validator("message")
    @classmethod
    def _msg(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Please type a message.")
        if len(v) > settings.chat_max_chars:
            raise ValueError(MSG["MSG_TOO_LONG"])
        return v


class ChatMessageOut(BaseModel):
    id: str
    sender: ChatSender
    mode: ChatMode
    text: str
    sent_at: datetime


class CoachReplyOut(BaseModel):
    user_message: ChatMessageOut
    reply: ChatMessageOut
    emotion: str
    crisis: bool
    disclaimer: str
    helpline: str | None = None
