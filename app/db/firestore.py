"""Firestore layout. Everything a student owns lives under users/{uid}, so access control is
"only ever touch your own uid" (NFR-S4) and account deletion is one recursive delete (BR-13).

users/{uid}                          profile + settings (+ onboarding answers in `profile`)
users/{uid}/logs/{YYYY-MM-DD}        daily check-in. Doc id = local date => one log per day (BR-01).
                                     Embeds the derived results: features, analysis (+SHAP), scores, intervention
users/{uid}/habits/{habit_code}      tracked habits (code from the approved catalogue, or "own_..." for a
                                     habit the student wrote, which also stores its name + kind)
users/{uid}/habit_checks/{date}      {"checks": {habit_code: {status, source, updated_at}}}
users/{uid}/chat/{auto-id}           AI Coach messages, content encrypted (NFR-S3)
users/{uid}/notifications/{key}      in-app notifications; doc id = dedupe key (BR-09 caps)

Browsers have no direct Firestore access (firestore.rules denies everything); only this backend
(Admin SDK) reads and writes.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from google.cloud.firestore import CollectionReference, DocumentReference

from app.core.firebase import get_db
from app.core.timeutil import ensure_aware
from app.domain.enums import level_from_score


def user_ref(uid: str) -> DocumentReference:
    return get_db().collection("users").document(uid)


def logs_col(uid: str) -> CollectionReference:
    return user_ref(uid).collection("logs")


def habits_col(uid: str) -> CollectionReference:
    return user_ref(uid).collection("habits")


def checks_col(uid: str) -> CollectionReference:
    return user_ref(uid).collection("habit_checks")


def chat_col(uid: str) -> CollectionReference:
    return user_ref(uid).collection("chat")


def notifications_col(uid: str) -> CollectionReference:
    return user_ref(uid).collection("notifications")


def day_id(d: date) -> str:
    return d.isoformat()


def parse_day(s: str) -> date:
    return date.fromisoformat(s)


@dataclass
class User:
    uid: str
    email: str
    full_name: str
    timezone: str
    created_at: datetime
    email_verified: bool = False
    language: str = "en"
    notifications_enabled: bool = True
    retraining_consent: bool = False
    profile: dict[str, Any] | None = None
    auth_time: int | None = None  # from the ID token (seconds since epoch)

    @classmethod
    def from_doc(cls, uid: str, d: dict[str, Any], claims: dict[str, Any] | None = None) -> "User":
        claims = claims or {}
        return cls(
            uid=uid,
            email=d.get("email", ""),
            full_name=d.get("full_name", ""),
            timezone=d.get("timezone", "UTC"),
            created_at=ensure_aware(d["created_at"]),
            email_verified=bool(claims.get("email_verified", False)),
            language=d.get("language", "en"),
            notifications_enabled=d.get("notifications_enabled", True),
            retraining_consent=d.get("retraining_consent", False),
            profile=d.get("profile"),
            auth_time=claims.get("auth_time"),
        )

    @property
    def onboarded(self) -> bool:
        return bool(self.profile and self.profile.get("commitment_accepted"))

    def public(self) -> dict[str, Any]:
        return {
            "id": self.uid,
            "email": self.email,
            "full_name": self.full_name,
            "timezone": self.timezone,
            "language": self.language,
            "notifications_enabled": self.notifications_enabled,
            "retraining_consent": self.retraining_consent,
            "is_verified": self.email_verified,
            "onboarded": self.onboarded,
        }


@dataclass
class LogDoc:
    """A daily log document with its embedded analysis results."""

    log_date: date
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_snapshot(cls, snap: Any) -> "LogDoc":
        return cls(parse_day(snap.id), snap.to_dict() or {})

    @property
    def analysis(self) -> dict[str, Any]:
        return self.data.get("analysis") or {}

    def target(self, name: str) -> dict[str, Any]:
        """Stored prediction, with the level taken from its score (BR-04). Logs analysed before the level
        followed the score hold the most likely class instead, which can disagree with the bands."""
        t = self.analysis.get(name) or {}
        return {**t, "level": level_from_score(t["pct"]).value} if t.get("pct") is not None else t

    def pct(self, name: str) -> int | None:
        return self.target(name).get("pct")
