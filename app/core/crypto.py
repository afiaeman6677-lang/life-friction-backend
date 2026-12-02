"""Encryption of sensitive text at rest (NFR-S3) using Fernet (AES-128-CBC + HMAC-SHA256).

Production requires CHAT_ENCRYPTION_KEY (enforced in config). Development/tests fall back to a
fixed key so the app runs without setup; that key is public, so never use it for real data.
"""

import base64
import hashlib
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import settings

_DEV_KEY = base64.urlsafe_b64encode(hashlib.sha256(b"lifefriction-dev-only-key").digest()).decode()


@lru_cache
def _fernet() -> Fernet:
    return Fernet((settings.chat_encryption_key or _DEV_KEY).encode())


def encrypt_text(text: str) -> bytes:
    return _fernet().encrypt(text.encode("utf-8"))


def decrypt_text(blob: bytes) -> str:
    try:
        return _fernet().decrypt(blob).decode("utf-8")
    except InvalidToken:
        return ""  # key rotated / corrupted: never crash a chat history read
