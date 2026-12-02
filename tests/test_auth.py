"""Firebase-authenticated API access (FR-01, FR-02, FR-04, NFR-S4)."""

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.messages import MSG
from app.db.firestore import user_ref
from tests.conftest import CHECKIN, firebase_sign_in, firebase_sign_up, make_user


def test_me_provisions_profile_on_first_call(client: TestClient) -> None:
    h = make_user(client, onboard=False)
    me = client.get("/api/auth/me", headers=h).json()
    assert me["email"] == "student@example.com" and me["full_name"] == "Sara Khan"
    assert me["timezone"] == "Asia/Karachi" and me["is_verified"] is True
    assert me["next"] == "onboarding"


def test_next_screen_routing(client: TestClient) -> None:
    h = make_user(client)
    assert client.get("/api/auth/me", headers=h).json()["next"] == "check_in"
    client.post("/api/logs/daily", headers=h, json=CHECKIN)
    assert client.get("/api/auth/me", headers=h).json()["next"] == "dashboard"


def test_unverified_email_is_blocked(client: TestClient) -> None:
    h = make_user(client, verified=False, onboard=False)
    r = client.get("/api/auth/me", headers=h)
    assert r.status_code == 403 and r.json()["code"] == "email_not_verified"
    assert r.json()["message"] == MSG["NOT_VERIFIED"]


@pytest.mark.parametrize("header", [None, "Bearer garbage", "Bearer ", "Basic abc"])
def test_missing_or_invalid_token(client: TestClient, header: str | None) -> None:
    r = client.get("/api/auth/me", headers={"Authorization": header} if header else {})
    assert r.status_code == 401


def test_update_me_syncs_name(client: TestClient) -> None:
    h = make_user(client)
    r = client.patch("/api/auth/me", headers=h, json={"full_name": " New Name ", "timezone": "Europe/London"})
    assert r.status_code == 200
    assert r.json()["full_name"] == "New Name" and r.json()["timezone"] == "Europe/London"
    assert client.patch("/api/auth/me", headers=h, json={"timezone": "Mars/Base"}).status_code == 400


def test_delete_account_needs_recent_login(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    h = make_user(client)
    monkeypatch.setattr(settings, "recent_login_seconds", -1)  # token is "too old"
    r = client.post("/api/auth/delete-account", headers=h)
    assert r.status_code == 401 and r.json()["code"] == "requires_recent_login"


def test_delete_account_removes_everything(client: TestClient) -> None:
    h = make_user(client)
    client.post("/api/logs/daily", headers=h, json=CHECKIN)
    client.post("/api/coach/messages", headers=h, json={"message": "hello"})
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    assert client.post("/api/auth/delete-account", headers=h).status_code == 200
    assert not user_ref(uid).get().exists
    assert list(user_ref(uid).collections()) == []  # no sub-collections left (BR-13)
    with pytest.raises(AssertionError):  # the Firebase Auth account is gone too
        firebase_sign_in("student@example.com")


def test_users_are_isolated(client: TestClient) -> None:
    a = make_user(client, "a@example.com")
    b = make_user(client, "b@example.com")
    day = client.post("/api/logs/daily", headers=a, json=CHECKIN).json()["analysis"]["intervention"]["id"]
    assert client.post(f"/api/interventions/{day}/acted", headers=b, json={"acted_on": True}).status_code == 404
    assert client.get("/api/logs", headers=b).json() == []
    assert client.get("/api/logs", headers=a).json() != []


def test_sign_up_helper_rejects_duplicate_email(client: TestClient) -> None:
    firebase_sign_up("dup@example.com")
    with pytest.raises(AssertionError, match="EMAIL_EXISTS"):
        firebase_sign_up("dup@example.com")
