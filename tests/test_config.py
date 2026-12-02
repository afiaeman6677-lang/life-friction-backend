"""Production configuration guards: a misconfigured deploy must fail at startup, not on first request."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings

PROD = {
    "environment": "production",
    "firebase_project_id": "lifefriction-prod",
    "chat_encryption_key": "B0jrphAPOY7pg92AN0c9MN4yecczLMdwnx4OkA1KFUk=",
}


@pytest.fixture
def no_emulators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRESTORE_EMULATOR_HOST", raising=False)
    monkeypatch.delenv("FIREBASE_AUTH_EMULATOR_HOST", raising=False)


def test_valid_production_config(no_emulators: None, tmp_path: Path) -> None:
    key = tmp_path / "sa.json"
    key.write_text("{}")
    s = Settings(**PROD, firebase_credentials=key, _env_file=None)
    assert s.environment == "production" and not s.using_emulators


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"chat_encryption_key": None}, "CHAT_ENCRYPTION_KEY"),
        ({"firebase_project_id": "demo-lifefriction"}, "FIREBASE_PROJECT_ID"),
        ({"firebase_credentials": Path("/nope/missing.json")}, "FIREBASE_CREDENTIALS"),
    ],
)
def test_production_guards(no_emulators: None, tmp_path: Path, override: dict, error: str) -> None:
    key = tmp_path / "sa.json"
    key.write_text("{}")
    with pytest.raises(ValidationError, match=error):
        Settings(**{**PROD, "firebase_credentials": key, **override}, _env_file=None)


def test_production_refuses_emulators(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FIRESTORE_EMULATOR_HOST", "127.0.0.1:8085")
    key = tmp_path / "sa.json"
    key.write_text("{}")
    with pytest.raises(ValidationError, match="emulator"):
        Settings(**PROD, firebase_credentials=key, _env_file=None)


def test_render_generated_key_is_a_valid_fernet_key() -> None:
    """render.yaml uses generateValue for CHAT_ENCRYPTION_KEY: Render produces STANDARD base64 of 256 bits
    (may contain '+' and '/'), while Fernet expects URL-safe base64. Both must work."""
    import base64
    import os

    from cryptography.fernet import Fernet

    standard = base64.b64encode(bytes([0xFB, 0xFF] * 16)).decode()
    assert "+" in standard and "/" in standard
    for key in (standard, base64.b64encode(os.urandom(32)).decode(), PROD["chat_encryption_key"]):
        f = Fernet(key.encode())
        assert f.decrypt(f.encrypt(b"hello")) == b"hello"
