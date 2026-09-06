from __future__ import annotations

import base64
import binascii
import logging
import secrets
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from terentiy.server.dao.contracts import ServerDaos
from terentiy.server.image_store import InMemoryImageStore, LatestImage
from terentiy.server.installation_codes import InstallationCodeRegistry
from terentiy.server.security import password_hash, password_matches, secret_hash


LOGGER = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class TerentiyService:
    """Ядро серверных сценариев Terentiy.

    Основные сценарии использования:

    * Первое подключение мобильного приложения: ``activate_mobile()`` создаёт
      устройство и выдаёт bearer-токен. При следующих запусках клиент вызывает
      ``login_mobile()``, затем ``authenticate(token, "mobile")`` и
      ``list_agents(mobile_id)`` или ``get_latest_image(mobile_id, agent_id)``.
      Задача сценария — дать жильцу доступ только к устройствам его дома.
    * Подключение агента: ``activate_agent()`` регистрирует агент и выдаёт его
      идентификатор с device-токеном. Агент проверяется через
      ``authenticate(token, "agent")``, после чего передаёт телеметрию через
      ``update_status()`` и последний кадр через ``save_latest_image()``.
      Задача сценария — принимать данные только от зарегистрированного агента.
    * Просмотр камер: после аутентификации мобильного приложения
      ``get_latest_image()`` проверяет принадлежность агента дому и возвращает
      сохранённый кадр. Задача сценария — изолировать данные разных домов.
    """

    def __init__(self, daos: ServerDaos, codes: InstallationCodeRegistry, offline_after: int = 30) -> None:
        """Создать сервис с DAO, реестром кодов установки и порогом offline."""
        LOGGER.debug("Создание TerentiyService | offline_after=%s", offline_after)
        self.daos, self.codes, self.offline_after = daos, codes, offline_after
        self.image_store = InMemoryImageStore()

    def _installation(self, code: str) -> tuple[str, str]:
        """Проверить код установки, создать household при необходимости и вернуть его ID и имя."""
        LOGGER.debug("Проверка кода установки | code_length=%s", len(code))
        installation = self.codes.find(code)
        if installation is None:
            raise ServiceError(401, "invalid_installation_code", "Installation code is invalid")
        self.daos.households.ensure(installation.household_id, installation.household_name, iso_now())
        return installation.household_id, installation.household_name

    def activate_mobile(self, body: dict[str, Any]) -> dict[str, str]:
        """Активировать новое мобильное устройство и выдать ему bearer-токен."""
        LOGGER.debug("Активация мобильного устройства | device_id=%s", body.get("device_id"))
        code, device_id, pin = (str(body.get(key, "")) for key in ("installation_code", "device_id", "pin"))
        if not device_id or not (pin.isdigit() and len(pin) == 6):
            raise ServiceError(422, "invalid_activation", "device_id and a six-digit PIN are required")
        household_id, _name = self._installation(code)
        if self.daos.mobiles.find(device_id) is not None:
            raise ServiceError(409, "device_already_activated", "Mobile device is already activated")
        self.daos.mobiles.create(device_id, household_id, password_hash(pin), iso_now())
        return self._issue_mobile_token(device_id, household_id)

    def login_mobile(self, body: dict[str, Any]) -> dict[str, str]:
        """Проверить PIN активированного устройства и выдать новый bearer-токен."""
        LOGGER.debug("Вход мобильного устройства | device_id=%s", body.get("device_id"))
        device_id, pin = str(body.get("device_id", "")), str(body.get("pin", ""))
        device = self.daos.mobiles.find(device_id)
        if device is None or not password_matches(pin, str(device["pin_hash"])):
            raise ServiceError(401, "invalid_pin", "Device ID or PIN is invalid")
        return self._issue_mobile_token(device_id, str(device["household_id"]))

    def _issue_mobile_token(self, device_id: str, household_id: str) -> dict[str, str]:
        """Создать и сохранить токен мобильного устройства для указанного дома."""
        LOGGER.debug("Выдача токена мобильному устройству | device_id=%s | household_id=%s", device_id, household_id)
        token = secrets.token_urlsafe(32)
        self.daos.tokens.create(secret_hash(token), "mobile", device_id, iso_now())
        return {"access_token": token, "token_type": "bearer", "household_id": household_id}

    def activate_agent(self, body: dict[str, Any]) -> dict[str, str]:
        """Зарегистрировать агента установки и вернуть его ID с device-токеном."""
        LOGGER.debug("Активация агента | agent_name=%s | camera_id=%s | software_version=%s", body.get("agent_name"), body.get("camera_id"), body.get("software_version"))
        code = str(body.get("installation_code", ""))
        required = ("agent_name", "camera_id", "software_version")
        if any(not isinstance(body.get(key), str) or not body[key].strip() for key in required):
            raise ServiceError(422, "invalid_agent_activation", f"Required fields: {', '.join(required)}")
        household_id, _name = self._installation(code)
        agent_id, token = str(uuid4()), secrets.token_urlsafe(32)
        with self.daos.transaction():
            self.daos.agents.create((agent_id, household_id, body["agent_name"], body["camera_id"], body["software_version"], iso_now()))
            self.daos.tokens.create(secret_hash(token), "agent", agent_id, iso_now())
        return {"agent_id": agent_id, "device_token": token}

    def authenticate(self, token: str, principal_type: str) -> str:
        """Вернуть ID владельца действующего токена требуемого типа или вызвать ServiceError."""
        LOGGER.debug("Аутентификация principal | principal_type=%s | token_length=%s", principal_type, len(token))
        row = self.daos.tokens.find_principal(secret_hash(token), principal_type)
        if row is None:
            raise ServiceError(401, "unauthorized", "Valid bearer token required")
        return str(row["principal_id"])

    def household_for_mobile(self, device_id: str) -> str:
        """Вернуть household мобильного устройства, подтверждая его регистрацию."""
        LOGGER.debug("Поиск household мобильного устройства | device_id=%s", device_id)
        device = self.daos.mobiles.find(device_id)
        if device is None:
            raise ServiceError(401, "unauthorized", "Mobile device is not registered")
        return str(device["household_id"])

    def update_status(self, agent_id: str, body: dict[str, Any]) -> dict[str, str]:
        """Проверить и сохранить последний heartbeat и технический статус агента."""
        LOGGER.debug("Обновление статуса агента | agent_id=%s | fields=%s", agent_id, sorted(body))
        required = ("reported_at", "agent_online", "camera_connected", "stream_active", "ml_ready", "queue_size", "software_version")
        if any(key not in body for key in required):
            raise ServiceError(422, "invalid_status", f"Required fields: {', '.join(required)}")
        self.daos.device_status.upsert((agent_id, body["reported_at"], int(bool(body["agent_online"])), int(bool(body["camera_connected"])), int(bool(body["stream_active"])), int(bool(body["ml_ready"])), int(body["queue_size"]), body["software_version"], body.get("model_version"), body.get("last_frame_at")))
        return {"agent_id": agent_id, "status": "accepted"}

    def list_agents(self, mobile_id: str) -> dict[str, Any]:
        """Вернуть агентов дома мобильного устройства с вычисленным признаком online."""
        LOGGER.debug("Получение списка агентов | mobile_id=%s", mobile_id)
        household_id = self.household_for_mobile(mobile_id)
        rows = self.daos.agents.list_for_household(household_id)
        now = datetime.now(timezone.utc)
        for row in rows:
            reported = row.get("reported_at")
            row["online"] = bool(row.get("agent_online")) and bool(reported) and (now - datetime.fromisoformat(str(reported).replace("Z", "+00:00"))).total_seconds() <= self.offline_after
            for key in ("agent_online", "camera_connected", "stream_active", "ml_ready"):
                if row.get(key) is not None: row[key] = bool(row[key])
        return {"items": rows}

    def save_latest_image(self, agent_id: str, body: dict[str, Any]) -> dict[str, str]:
        """Проверить Base64-поля и сохранить последний ML-кадр с метаданными агента."""
        LOGGER.debug("Сохранение последнего кадра | agent_id=%s | fields=%s", agent_id, sorted(body))
        try:
            content, motion = base64.b64decode(body["content_base64"], validate=True), base64.b64decode(body["motion_content_base64"], validate=True)
        except (KeyError, ValueError, binascii.Error) as error:
            raise ServiceError(422, "invalid_image", "Image content is not valid Base64") from error
        self.image_store.put(agent_id, LatestImage(content, body["captured_at"], body["model_name"], body["model_version"], body["detection"], motion, body["motion"]))
        return {"agent_id": agent_id, "status": "accepted"}

    def get_latest_image(self, mobile_id: str, agent_id: str) -> dict[str, Any]:
        """Вернуть последний кадр агента, если он принадлежит дому мобильного устройства."""
        LOGGER.debug("Получение последнего кадра | mobile_id=%s | agent_id=%s", mobile_id, agent_id)
        if not self.daos.agents.belongs_to_household(agent_id, self.household_for_mobile(mobile_id)):
            raise ServiceError(404, "agent_not_found", "Agent not found")
        image = self.image_store.get(agent_id)
        if image is None: raise ServiceError(404, "image_not_available", "Agent has not sent an image")
        return {"agent_id": agent_id, "captured_at": image.captured_at, "model_name": image.model_name, "model_version": image.model_version, "detection": image.detection, "motion": image.motion, "media_type": "image/jpeg", "content_base64": base64.b64encode(image.content).decode(), "motion_content_base64": base64.b64encode(image.motion_content).decode()}
