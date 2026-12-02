"""Time-zone aware helpers. All "days" in the app are the student's local calendar days (BR-01)."""

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.domain.enums import TimeBucket


def utcnow() -> datetime:
    return datetime.now(UTC)


def is_valid_timezone(name: str) -> bool:
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return False
    return True


def local_now(tz_name: str, now: datetime | None = None) -> datetime:
    now = now or datetime.now(UTC)
    return now.astimezone(ZoneInfo(tz_name))


def local_today(tz_name: str, now: datetime | None = None) -> date:
    return local_now(tz_name, now).date()


def time_bucket(local_dt: datetime) -> TimeBucket:
    """BR-14: Morning 05:00-11:59, Afternoon 12:00-17:59, Night 18:00-04:59."""
    h = local_dt.hour
    if 5 <= h < 12:
        return TimeBucket.MORNING
    if 12 <= h < 18:
        return TimeBucket.AFTERNOON
    return TimeBucket.NIGHT


def ensure_aware(dt: datetime) -> datetime:
    """SQLite returns naive datetimes; we always store UTC, so re-attach UTC."""
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
