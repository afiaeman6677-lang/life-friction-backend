"""Test setup. API tests run against the Firebase Auth + Firestore EMULATORS (real Firebase behaviour,
no mocks). Start them first, from the repo root:

    firebase emulators:start --only auth,firestore

Pure-logic and model tests (test_rules.py, test_model.py) don't need the emulators.
Env vars must be set before any `app.*` import because settings are read at import time.
"""

import os

os.environ.setdefault("FIRESTORE_EMULATOR_HOST", "127.0.0.1:8085")
os.environ.setdefault("FIREBASE_AUTH_EMULATOR_HOST", "127.0.0.1:9099")
os.environ.update(
    ENVIRONMENT="test",
    # Must equal the emulators' project (`.firebaserc` default): the Auth emulator's REST sign-up endpoint
    # always creates users in that project. Tests wipe this emulator data; it is local and disposable.
    FIREBASE_PROJECT_ID=os.environ.get("GCLOUD_PROJECT", "demo-lifefriction"),
    LLM_API_KEY="",
    REQUIRE_EMAIL_VERIFICATION="true",
)

from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.firebase import update_auth_user
from app.main import app
from app.ml.registry import get_registry

FS_HOST = os.environ["FIRESTORE_EMULATOR_HOST"]
AUTH_HOST = os.environ["FIREBASE_AUTH_EMULATOR_HOST"]
PROJECT = os.environ["FIREBASE_PROJECT_ID"]
PASSWORD = "Secret123"
CHECKIN = {
    "sleep_hours": 7,
    "stress": "Medium",
    "workload": "Moderate",
    "mood": "Neutral",
    "progress": "Partially done",
}

MODELS_AVAILABLE = get_registry().load()
needs_models = pytest.mark.skipif(not MODELS_AVAILABLE, reason="train models first: python -m training.train")


def _emulators_up() -> bool:
    try:
        httpx.get(f"http://{FS_HOST}/", timeout=1.5)
        httpx.get(f"http://{AUTH_HOST}/", timeout=1.5)
    except httpx.HTTPError:
        return False
    return True


EMULATORS_UP = _emulators_up()
EMULATOR_MSG = "Firebase emulators not running. From the repo root: firebase emulators:start --only auth,firestore"


def wipe_emulators() -> None:
    httpx.delete(f"http://{FS_HOST}/emulator/v1/projects/{PROJECT}/databases/(default)/documents", timeout=10)
    httpx.delete(f"http://{AUTH_HOST}/emulator/v1/projects/{PROJECT}/accounts", timeout=10)


@pytest.fixture(scope="session")
def _app_client() -> Iterator[TestClient]:
    if not EMULATORS_UP:
        pytest.fail(EMULATOR_MSG, pytrace=False)
    wipe_emulators()  # start from a clean emulator state
    with TestClient(app) as c:  # runs the lifespan once (Firebase init + model load)
        yield c


@pytest.fixture
def client(_app_client: TestClient) -> Iterator[TestClient]:
    yield _app_client
    wipe_emulators()
    reg = get_registry()
    if MODELS_AVAILABLE and not reg.available:
        reg.load()


@pytest.fixture
def no_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate missing / broken model artifacts."""
    reg = get_registry()
    monkeypatch.setattr(reg, "available", False)
    monkeypatch.setattr(reg, "reason", "artifact missing: test")
    monkeypatch.setattr(reg, "ensure_loaded", lambda: False)


# ---------------- Firebase Auth emulator helpers (what the browser SDK does) ----------------
def _identity(path: str, body: dict) -> dict:
    r = httpx.post(f"http://{AUTH_HOST}/identitytoolkit.googleapis.com/v1/{path}?key=fake-api-key", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def firebase_sign_up(email: str, password: str = PASSWORD) -> str:
    return _identity("accounts:signUp", {"email": email, "password": password, "returnSecureToken": True})["localId"]


def firebase_sign_in(email: str, password: str = PASSWORD) -> str:
    body = {"email": email, "password": password, "returnSecureToken": True}
    return _identity("accounts:signInWithPassword", body)["idToken"]


def make_user(
    client: TestClient,
    email: str = "student@example.com",
    name: str = "Sara Khan",
    *,
    verified: bool = True,
    onboard: bool = True,
    tz: str = "Asia/Karachi",
) -> dict[str, str]:
    """Create a Firebase user (verified by default) and return auth headers for the API."""
    uid = firebase_sign_up(email)
    update_auth_user(uid, email_verified=verified, display_name=name)
    headers = {"Authorization": f"Bearer {firebase_sign_in(email)}", "X-Timezone": tz}
    if onboard:
        r = client.put(
            "/api/profile",
            headers=headers,
            json={
                "behavior_types": ["distracted"],
                "friction_factors": ["tired"],
                "goals": ["Improve focus"],
                "commitment_accepted": True,
            },
        )
        assert r.status_code == 200, r.text
    return headers
