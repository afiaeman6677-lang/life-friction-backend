"""Application settings, loaded from environment variables / `.env`.

Every tunable business parameter from the SRS lives here so it can be changed
without touching code (SRS 5.6 "implementation-specific items").
"""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _unquote(v: str) -> str:
    return v.strip().strip("\"'").strip()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # --- App ---
    environment: Literal["development", "test", "production"] = "development"
    api_prefix: str = "/api"
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]  # comma-separated in env

    # --- Firebase (Auth + Firestore) ---
    # Local dev/tests: run the emulators and set FIRESTORE_EMULATOR_HOST / FIREBASE_AUTH_EMULATOR_HOST.
    # Production: FIREBASE_CREDENTIALS = path to the service-account JSON (never commit it).
    firebase_project_id: str = "demo-lifefriction"
    firebase_credentials: Path | None = None
    firestore_emulator_host: str | None = None
    firebase_auth_emulator_host: str | None = None
    require_email_verification: bool = True  # FR-01: unverified accounts can't use the app
    recent_login_seconds: int = 300  # account deletion requires a fresh sign-in (replaces password re-entry)

    # --- Encryption of chat content at rest (NFR-S3). Fernet key (urlsafe base64, 32 bytes). ---
    chat_encryption_key: str | None = None

    # --- Domain (SRS business rules) ---
    default_timezone: str = "Asia/Karachi"  # CI-4
    sleep_min: float = 4.0  # FR-07
    sleep_max: float = 10.0
    hs_initial: float = 0.0  # BR-05 HS(0)
    hs_decay: float = 0.025  # BR-05 HDP
    hs_growth: float = 0.15  # BR-05 HGP
    max_habits_per_kind: int = 5  # BR-07
    max_behavior_types: int = 2  # BR-07

    # --- ML ---
    model_dir: Path = BACKEND_DIR / "artifacts" / "v2"
    max_analysis_attempts: int = 3  # NFR-R2

    # --- AI Coach / LLM (SI-3, BR-12) ---
    llm_api_key: str | None = None  # empty => scripted fallback coach
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 15.0
    chat_max_chars: int = 1000
    chat_max_per_hour: int = 30
    # Shown on the crisis card (FR-21). Must be confirmed by the team/psychologist before launch.
    crisis_helpline: str | None = None

    @field_validator("firebase_project_id", "firebase_credentials", "chat_encryption_key", mode="before")
    @classmethod
    def _strip_quotes(cls, v: object) -> object:
        """Dashboards (e.g. Render) store values verbatim: `"life-friction"` would keep its quotes."""
        return _unquote(v) if isinstance(v, str) else v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip().startswith("["):
            return [_unquote(o).rstrip("/") for o in v.split(",") if _unquote(o)]
        return v

    @model_validator(mode="after")
    def _production_guards(self) -> "Settings":
        if self.environment == "production":
            if not self.chat_encryption_key:
                raise ValueError("CHAT_ENCRYPTION_KEY must be set in production")
            if self.using_emulators:
                raise ValueError("Firebase emulator variables must not be set in production")
            if self.firebase_project_id.startswith("demo-"):
                raise ValueError("FIREBASE_PROJECT_ID must be your real Firebase project id in production")
            if not self.firebase_credentials or not self.firebase_credentials.is_file():
                raise ValueError(
                    "FIREBASE_CREDENTIALS must point to the service-account JSON in production "
                    "(on Render: Secret File -> /etc/secrets/firebase-service-account.json)"
                )
            # A mismatch makes Firebase reject EVERY ID token (wrong audience), so fail at startup instead.
            try:
                key_project = json.loads(self.firebase_credentials.read_text(encoding="utf-8")).get("project_id")
            except (OSError, ValueError, AttributeError) as e:
                raise ValueError("FIREBASE_CREDENTIALS is not a valid service-account JSON file") from e
            if key_project != self.firebase_project_id:
                raise ValueError(
                    f"FIREBASE_PROJECT_ID is '{self.firebase_project_id}' but the service-account key belongs to "
                    f"project '{key_project}'. Set FIREBASE_PROJECT_ID to the project ID (not the display name)."
                )
        return self

    @property
    def using_emulators(self) -> bool:
        return bool(self.firestore_emulator_host or self.firebase_auth_emulator_host)


def export_emulator_hosts(s: Settings) -> None:
    """The Google/Firebase clients read the emulator hosts from the process environment only, so
    values that came from `.env` must be exported, or local dev would talk to real Google servers."""
    for name, value in (
        ("FIRESTORE_EMULATOR_HOST", s.firestore_emulator_host),
        ("FIREBASE_AUTH_EMULATOR_HOST", s.firebase_auth_emulator_host),
    ):
        if value:
            os.environ.setdefault(name, value)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    export_emulator_hosts(s)
    return s


settings: Settings = get_settings()
