"""AI Coach orchestration (UC-09, SD-3): rate limit -> safety -> context -> retrieve -> provider -> store."""

from datetime import timedelta
from typing import Any

from fastapi import status
from google.cloud.firestore import FieldFilter, Query

from app.coach import knowledge, safety
from app.coach.providers import CoachContext, CoachUnavailable, Provider, get_provider
from app.core.config import settings
from app.core.crypto import decrypt_text, encrypt_text
from app.core.errors import AppError
from app.core.firebase import get_db
from app.core.messages import MSG
from app.core.timeutil import local_today, utcnow
from app.db.firestore import LogDoc, User, chat_col, logs_col
from app.domain.enums import ChatMode, ChatSender, Friction
from app.services import habits as habit_service
from app.services.pipeline import all_log_dates, eligible_from
from app.services.scores import current_consistency

HISTORY_FOR_LLM = 6
HISTORY_LIMIT = 100


def _out(msg_id: str, m: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    return {
        "id": msg_id,
        "sender": m["sender"],
        "mode": m["mode"],
        "text": text if text is not None else decrypt_text(m["content_enc"]),
        "sent_at": m["sent_at"],
    }


def build_context(user: User) -> CoachContext:
    snaps = list(logs_col(user.uid).order_by("log_date", direction=Query.DESCENDING).limit(1).stream())
    latest = LogDoc.from_snapshot(snaps[0]) if snaps else None
    a = latest.analysis if latest else {}
    f = (latest.data.get("features") or {}) if latest else {}
    _, consistency = current_consistency(all_log_dates(user), eligible_from(user), local_today(user.timezone))
    return CoachContext(
        friction=a.get("friction_type"),
        productivity=latest.target("productivity").get("level") if latest else None,
        focus=latest.target("focus").get("level") if latest else None,
        consistency=consistency,
        resistency=habit_service.user_resistency(user),
        procrastination_risk=f.get("procrastination_risk"),
        sleep_avg_7day=f.get("sleep_avg_7day"),
        goals=list((user.profile or {}).get("goals") or []),
    )


def send_message(user: User, text: str, mode: ChatMode, provider: Provider | None = None) -> dict[str, Any]:
    col = chat_col(user.uid)
    hour_ago = utcnow() - timedelta(hours=1)
    recent_hour = col.where(filter=FieldFilter("sent_at", ">=", hour_ago)).stream()
    sent = sum(1 for s in recent_hour if (s.to_dict() or {}).get("sender") == ChatSender.USER.value)
    if sent >= settings.chat_max_per_hour:
        raise AppError(status.HTTP_429_TOO_MANY_REQUESTS, "chat_rate_limited", MSG["CHAT_RATE_LIMIT"])

    emotion = safety.emotion_label(text)
    crisis = safety.is_crisis(text)
    if crisis:
        reply = MSG["CRISIS_CARD"]  # coaching stops; no LLM call (BR-12)
    else:
        ctx = build_context(user)
        techniques = knowledge.retrieve(text, Friction(ctx.friction) if ctx.friction else None, emotion)
        last = col.order_by("sent_at", direction=Query.DESCENDING).limit(HISTORY_FOR_LLM).stream()
        history = [
            (m["sender"], decrypt_text(m["content_enc"]))
            for m in reversed([s.to_dict() or {} for s in last])
            if not m.get("crisis_flag")
        ]
        try:
            reply = (provider or get_provider()).reply(text, history, ctx, techniques, mode, emotion)
        except CoachUnavailable:
            raise AppError(status.HTTP_503_SERVICE_UNAVAILABLE, "coach_unavailable", MSG["MSG-15"]) from None

    now = utcnow()
    user_msg = {
        "sender": ChatSender.USER.value,
        "mode": mode.value,
        "content_enc": encrypt_text(text),
        "emotion_label": emotion,
        "crisis_flag": crisis,
        "sent_at": now,
    }
    coach_msg = {
        "sender": ChatSender.COACH.value,
        "mode": mode.value,
        "content_enc": encrypt_text(reply),
        "emotion_label": None,
        "crisis_flag": crisis,
        "sent_at": now + timedelta(milliseconds=1),
    }
    u_ref, c_ref = col.document(), col.document()
    batch = get_db().batch()
    batch.set(u_ref, user_msg)
    batch.set(c_ref, coach_msg)
    batch.commit()
    return {
        "user_message": _out(u_ref.id, user_msg, text),
        "reply": _out(c_ref.id, coach_msg, reply),
        "emotion": emotion,
        "crisis": crisis,
        "disclaimer": MSG["COACH_DISCLAIMER"],
        "helpline": settings.crisis_helpline if crisis else None,
    }


def history(user: User) -> list[dict[str, Any]]:
    snaps = chat_col(user.uid).order_by("sent_at", direction=Query.DESCENDING).limit(HISTORY_LIMIT).stream()
    return [_out(s.id, s.to_dict() or {}) for s in reversed(list(snaps))]


def clear(user: User) -> None:
    get_db().recursive_delete(chat_col(user.uid))
