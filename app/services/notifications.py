"""In-app notifications (CI-1, FR-09, FR-18, BR-09). Doc id = dedupe key => natural daily caps."""

import contextlib
from datetime import timedelta
from statistics import median
from typing import Any

from google.api_core.exceptions import AlreadyExists
from google.cloud.firestore import FieldFilter, Query

from app.core.firebase import get_db
from app.core.messages import MSG
from app.core.timeutil import local_now, utcnow
from app.db.firestore import User, day_id, logs_col, notifications_col
from app.domain.enums import NotificationKind

DEFAULT_REMINDER_MINUTES = 21 * 60  # FR-09 default usual logging time 21:00
REMINDER_DELAY_MINUTES = 60
LIST_LIMIT = 50


def _doc_id(key: str) -> str:
    return key.replace("/", "_")[:200]


def create_once(user: User, kind: NotificationKind, key: str, title: str, body: str, href: str) -> None:
    with contextlib.suppress(AlreadyExists):
        notifications_col(user.uid).document(_doc_id(key)).create(
            {
                "kind": kind.value,
                "title": title,
                "body": body[:400],
                "href": href,
                "created_at": utcnow(),
                "read_at": None,
            }
        )


def _usual_log_minutes(user: User) -> int:
    snaps = logs_col(user.uid).order_by("log_date", direction=Query.DESCENDING).limit(14).stream()
    minutes = [m for s in snaps if (m := (s.to_dict() or {}).get("local_minutes")) is not None]
    return int(median(minutes)) if minutes else DEFAULT_REMINDER_MINUTES


def ensure_daily_reminder(user: User) -> None:
    """FR-09: one reminder per day when no log exists an hour after the usual logging time."""
    if not user.notifications_enabled:
        return
    now = local_now(user.timezone)
    today = now.date()
    if logs_col(user.uid).document(day_id(today)).get().exists:
        return
    due = min(_usual_log_minutes(user) + REMINDER_DELAY_MINUTES, 23 * 60 + 59)
    if now.hour * 60 + now.minute >= due:
        create_once(
            user, NotificationKind.REMINDER, f"{today}:reminder", "Daily check-in", MSG["REMINDER"], "/check-in"
        )


def list_notifications(user: User) -> list[dict[str, Any]]:
    ensure_daily_reminder(user)
    since = utcnow() - timedelta(days=30)
    snaps = (
        notifications_col(user.uid)
        .where(filter=FieldFilter("created_at", ">=", since))
        .order_by("created_at", direction=Query.DESCENDING)
        .limit(LIST_LIMIT)
        .stream()
    )
    out = []
    for s in snaps:
        n = s.to_dict() or {}
        out.append(
            {
                "id": s.id,
                "kind": n["kind"],
                "title": n["title"],
                "body": n["body"],
                "href": n["href"],
                "created_at": n["created_at"],
                "read": n.get("read_at") is not None,
            }
        )
    return out


def mark_read(user: User, ids: list[str]) -> None:
    refs = [notifications_col(user.uid).document(_doc_id(i)) for i in ids if i]
    if not refs:
        return
    batch, now = get_db().batch(), utcnow()
    for snap in get_db().get_all(refs):
        if snap.exists and (snap.to_dict() or {}).get("read_at") is None:
            batch.update(snap.reference, {"read_at": now})
    batch.commit()
