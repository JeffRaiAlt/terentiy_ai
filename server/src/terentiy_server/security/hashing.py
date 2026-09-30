"""Локальные криптографические примитивы для токенов и PIN-кодов."""

from __future__ import annotations

import hashlib
import hmac
import secrets


def token_hash(token: str, pepper: str) -> str:
    """Получить HMAC bearer token с серверным pepper; исходный токен не хранится.

    Утечка таблицы ``access_tokens`` не даёт готового токена для API. HMAC, в
    отличие от простого SHA-256, требует ещё и секретный ``pepper`` сервера.
    """
    return hmac.new(pepper.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


def password_hash(password: str, salt: bytes | None = None) -> str:
    """Получить ``salt:hash`` PIN-кода через PBKDF2-HMAC-SHA256.

    Новый salt генерируется только при создании PIN. При проверке он передаётся
    обратно, чтобы повторить тот же derivation и сравнить результаты.
    """
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def password_matches(password: str, encoded: str) -> bool:
    """Проверить PIN в constant-time; неверный формат считается несовпадением."""
    try:
        salt_hex, expected = encoded.split(":", 1)
        actual = password_hash(password, bytes.fromhex(salt_hex)).split(":", 1)[1]
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(actual, expected)
