"""Криптографические операции, общие для прикладного сервиса и скриптов БД."""

from __future__ import annotations

import hashlib
import hmac
import secrets


def secret_hash(value: str) -> str:
    """Получить необратимый SHA-256 отпечаток токена или секрета."""
    return hashlib.sha256(value.encode()).hexdigest()


def password_hash(password: str, salt: bytes | None = None) -> str:
    """Хешировать пароль PBKDF2-SHA256 с индивидуальной случайной солью."""
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def password_matches(password: str, encoded: str) -> bool:
    """Сравнить пароль с сохраненным PBKDF2-хешем без утечки по времени."""
    salt_hex, expected = encoded.split(":", 1)
    actual = password_hash(password, bytes.fromhex(salt_hex)).split(":", 1)[1]
    return hmac.compare_digest(actual, expected)
