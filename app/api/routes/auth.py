"""/api/auth: the app-side account (FR-02, FR-04).

Sign-up, login, email verification, password reset/change and logout happen in the browser with the
Firebase Auth SDK. The frontend then sends `Authorization: Bearer <Firebase ID token>` on every call.
"""

from fastapi import APIRouter

from app.api.deps import CurrentUser
from app.core.messages import MSG
from app.schemas.user import MeOut, MessageOut, UserOut, UserUpdateIn
from app.services import users as svc

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me", response_model=MeOut)
def me(user: CurrentUser) -> dict:
    """Call right after Firebase login: creates the profile on first use and says where to go next."""
    return {**user.public(), "next": svc.next_screen(user)}


@router.patch("/me", response_model=UserOut)
def update_me(body: UserUpdateIn, user: CurrentUser) -> dict:
    svc.update_user(user, body.model_dump(exclude_unset=True, exclude_none=True))
    return user.public()


@router.post("/delete-account", response_model=MessageOut)
def delete_account(user: CurrentUser) -> MessageOut:
    """Frontend must re-authenticate (password) right before calling this."""
    svc.delete_account(user)
    return MessageOut(message=MSG["ACCOUNT_DELETED"])
