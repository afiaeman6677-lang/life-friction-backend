"""Production configuration guards: a misconfigured deploy must fail at startup, not on first request."""

import json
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


def _key(tmp_path: Path, project_id: str = PROD["firebase_project_id"]) -> Path:
    key = tmp_path / "sa.json"
    key.write_text(json.dumps({"type": "service_account", "project_id": project_id}))
    return key


def test_valid_production_config(no_emulators: None, tmp_path: Path) -> None:
    s = Settings(**PROD, firebase_credentials=_key(tmp_path), _env_file=None)
    assert s.environment == "production" and not s.using_emulators


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"chat_encryption_key": None}, "CHAT_ENCRYPTION_KEY"),
        ({"firebase_project_id": "demo-lifefriction"}, "FIREBASE_PROJECT_ID"),
        ({"firebase_credentials": Path("/nope/missing.json")}, "FIREBASE_CREDENTIALS"),
        # Deployed bug: display name entered instead of the project id -> every login rejected.
        ({"firebase_project_id": "Life Friction"}, "belongs to project 'lifefriction-prod'"),
    ],
)
def test_production_guards(no_emulators: None, tmp_path: Path, override: dict, error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        Settings(**{**PROD, "firebase_credentials": _key(tmp_path), **override}, _env_file=None)


def test_quoted_dashboard_values_are_unquoted(no_emulators: None, tmp_path: Path) -> None:
    """Deployed bug: Render stored FIREBASE_PROJECT_ID as '"life-friction"' (quotes pasted from a .env file)."""
    s = Settings(
        **{**PROD, "firebase_project_id": ' "lifefriction-prod" '},
        firebase_credentials=f'"{_key(tmp_path)}"',
        cors_origins="\"https://app.example.com/\", 'http://localhost:3000'",
        _env_file=None,
    )
    assert s.firebase_project_id == "lifefriction-prod"
    assert s.cors_origins == ["https://app.example.com", "http://localhost:3000"]


def test_production_refuses_invalid_key_file(no_emulators: None, tmp_path: Path) -> None:
    key = tmp_path / "sa.json"
    key.write_text("not json")
    with pytest.raises(ValidationError, match="not a valid service-account JSON"):
        Settings(**PROD, firebase_credentials=key, _env_file=None)


def test_production_refuses_emulators(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FIRESTORE_EMULATOR_HOST", "127.0.0.1:8085")
    with pytest.raises(ValidationError, match="emulator"):
        Settings(**PROD, firebase_credentials=_key(tmp_path), _env_file=None)


def test_emulator_hosts_from_env_file_reach_the_firebase_clients(
    no_emulators: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bug: hosts set only in .env never reached os.environ, so local dev (and the export script)
    talked to real Google servers. A .env emulator host must also trip the production guard."""
    import os

    from app.core.config import export_emulator_hosts

    monkeypatch.setattr(os, "environ", {})  # sandboxed: restored after the test
    env = tmp_path / ".env"
    env.write_text("FIRESTORE_EMULATOR_HOST=127.0.0.1:8085\nFIREBASE_AUTH_EMULATOR_HOST=127.0.0.1:9099\n")
    s = Settings(_env_file=env)
    assert s.using_emulators
    export_emulator_hosts(s)
    assert os.environ["FIRESTORE_EMULATOR_HOST"] == "127.0.0.1:8085"
    assert os.environ["FIREBASE_AUTH_EMULATOR_HOST"] == "127.0.0.1:9099"
    with pytest.raises(ValidationError, match="emulator"):
        Settings(**PROD, firebase_credentials=_key(tmp_path), _env_file=env)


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
