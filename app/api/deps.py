from typing import Annotated

from fastapi import Depends, Header, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.core.errors import AppError, unauthorized
from app.core.firebase import verify_id_token
from app.core.messages import MSG
from app.db.firestore import User
from app.services.users import get_or_create_user

_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    x_timezone: Annotated[str | None, Header()] = None,
) -> User:
    """Verify the Firebase ID token (Authorization: Bearer <token>) and load the student's profile.

    `X-Timezone` (browser IANA zone) is only used the first time, to create the profile (CI-4).
    """
    if creds is None:
        raise unauthorized()
    claims = verify_id_token(creds.credentials)
    if claims is None:
        raise unauthorized("session_expired", MSG["MSG-08"])
    if settings.require_email_verification and not claims.get("email_verified"):
        raise AppError(status.HTTP_403_FORBIDDEN, "email_not_verified", MSG["NOT_VERIFIED"])
    return get_or_create_user(claims, x_timezone)


CurrentUser = Annotated[User, Depends(get_current_user)]
