"""Firebase Admin SDK: one app, one Firestore client, ID-token verification.

Credentials, in order:
  1. FIREBASE_CREDENTIALS = path to a service-account JSON (production / real project).
  2. Emulators (FIRESTORE_EMULATOR_HOST / FIREBASE_AUTH_EMULATOR_HOST set): no credentials needed.
  3. Otherwise Google Application Default Credentials (e.g. when hosted on Google Cloud).
"""

import contextlib
import logging
from functools import lru_cache
from typing import Any

import firebase_admin
from firebase_admin import auth, credentials
from firebase_admin import firestore as fb_firestore
from google.auth.credentials import AnonymousCredentials
from google.cloud import firestore

from app.core.config import settings

log = logging.getLogger("app.firebase")


class _EmulatorCredential(credentials.Base):
    def get_credential(self) -> AnonymousCredentials:
        return AnonymousCredentials()


@lru_cache
def get_app() -> firebase_admin.App:
    if settings.firebase_credentials:
        cred: credentials.Base = credentials.Certificate(str(settings.firebase_credentials))
    elif settings.using_emulators:
        cred = _EmulatorCredential()
    else:
        cred = credentials.ApplicationDefault()
    app = firebase_admin.initialize_app(cred, {"projectId": settings.firebase_project_id}, name="lifefriction")
    log.info("firebase initialised project=%s emulators=%s", settings.firebase_project_id, settings.using_emulators)
    return app


@lru_cache
def get_db() -> firestore.Client:
    return fb_firestore.client(get_app())


def verify_id_token(token: str) -> dict[str, Any] | None:
    """Return the decoded claims, or None for any invalid / expired / malformed token."""
    try:
        return auth.verify_id_token(token, app=get_app(), clock_skew_seconds=10)
    except auth.ExpiredIdTokenError:
        return None
    except (auth.InvalidIdTokenError, auth.RevokedIdTokenError, ValueError) as e:
        # Reason only (e.g. wrong audience / project); never the token itself.
        log.warning("id_token_rejected reason=%s: %s", type(e).__name__, str(e)[:200])
        return None
    except auth.CertificateFetchError:
        log.exception("firebase_certificate_fetch_failed")
        return None


def update_auth_user(uid: str, **fields: Any) -> None:
    auth.update_user(uid, app=get_app(), **fields)


def delete_auth_user(uid: str) -> None:
    with contextlib.suppress(auth.UserNotFoundError):
        auth.delete_user(uid, app=get_app())
