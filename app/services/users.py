"""Account data (FR-01, FR-04) on top of Firebase Auth.

Firebase Auth owns credentials: sign-up, password policy, email verification, password reset and
login throttling all happen in the browser via the Firebase SDK. This module owns the app-side
profile document and account deletion.
"""

import hashlib
import logging
from typing import Any

from fastapi import status
from google.api_core.exceptions import AlreadyExists

from app.core.config import settings
from app.core.errors import AppError
from app.core.firebase import delete_auth_user, get_db, update_auth_user
from app.core.logging import audit
from app.core.timeutil import is_valid_timezone, local_today, utcnow
from app.db.firestore import User, logs_col, user_ref
from app.services.habits import add_default_habits

log = logging.getLogger("app.users")


def uid_hash(uid: str) -> str:
    """Pseudonymous id for audit logs (no emails / names in logs)."""
    return hashlib.sha256(uid.encode()).hexdigest()[:12]


def get_or_create_user(claims: dict[str, Any], tz_hint: str | None) -> User:
    """Load users/{uid}; on the first authenticated request create it (plus the default habits)."""
    uid = claims["uid"]
    ref = user_ref(uid)
    snap = ref.get()
    if snap.exists:
        return User.from_doc(uid, snap.to_dict() or {}, claims)

    email = (claims.get("email") or "").lower()
    doc = {
        "email": email,
        "full_name": (claims.get("name") or email.split("@")[0] or "Student")[:100],
        "timezone": tz_hint if tz_hint and is_valid_timezone(tz_hint) else settings.default_timezone,
        "language": "en",
        "notifications_enabled": True,
        "retraining_consent": False,
        "profile": None,
        "created_at": utcnow(),
    }
    try:
        ref.create(doc)  # fails if a concurrent first request already created it
    except AlreadyExists:
        return User.from_doc(uid, ref.get().to_dict() or {}, claims)
    user = User.from_doc(uid, doc, claims)
    add_default_habits(user)
    audit.info("user_provisioned user=%s", uid_hash(uid))
    return user


def update_user(user: User, fields: dict[str, Any]) -> User:
    if not fields:
        return user
    if "full_name" in fields:
        fields["full_name"] = fields["full_name"].strip()
        update_auth_user(user.uid, display_name=fields["full_name"])  # keep Firebase in sync
    user_ref(user.uid).update(fields)
    for k, v in fields.items():
        setattr(user, k, v)
    return user


def next_screen(user: User) -> str:
    """FR-02 routing: onboarding first, then today's check-in if missing, else the dashboard."""
    if not user.onboarded:
        return "onboarding"
    today = local_today(user.timezone).isoformat()
    return "dashboard" if logs_col(user.uid).document(today).get().exists else "check_in"


def delete_account(user: User) -> None:
    """FR-04 / BR-13: remove every document of the student, then the Firebase Auth account.

    Requires a fresh sign-in (the frontend re-authenticates with the password first), which replaces
    sending the password to this API.
    """
    now = int(utcnow().timestamp())
    if not user.auth_time or now - int(user.auth_time) > settings.recent_login_seconds:
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "requires_recent_login",
            "For your security, please enter your password again to delete your account.",
        )
    get_db().recursive_delete(user_ref(user.uid))
    delete_auth_user(user.uid)
    audit.info("account_deleted user=%s", uid_hash(user.uid))
