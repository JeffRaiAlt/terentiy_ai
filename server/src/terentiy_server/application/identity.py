"""Use-cases активации и аутентификации без зависимости от ORM."""
from __future__ import annotations

import secrets
from typing import Any
from uuid import uuid4

from terentiy_server.application.common import ServiceError, utc_now
from terentiy_server.application.installations import InstallationCodeRegistry
from terentiy_server.application.repositories import AgentRecord, HouseholdRecord, MobileRecord, TokenRecord
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory
from terentiy_server.config.settings import SecurityConfig
from terentiy_server.domain.types import PrincipalType
from terentiy_server.security.hashing import password_hash, password_matches, token_hash


class SqlAlchemyIdentityService:
    def __init__(self, uows: UnitOfWorkFactory, installations: InstallationCodeRegistry, security: SecurityConfig) -> None:
        self.uows, self.installations, self.security = uows, installations, security

    def activate_mobile(self, body: dict[str, Any]) -> dict[str, str]:
        device_id, pin = str(body.get("device_id", "")).strip(), str(body.get("pin", ""))
        if not device_id or not (pin.isdigit() and len(pin) == 6): raise ServiceError(422, "invalid_activation", "device_id and a six-digit PIN are required")
        with self.uows() as uow:
            household = self._ensure_household(uow, str(body.get("installation_code", "")))
            if uow.identity.mobile(device_id): raise ServiceError(409, "device_already_activated", "Mobile device is already activated")
            uow.identity.save_mobile(MobileRecord(device_id, household.id, password_hash(pin), utc_now()))
            return {"access_token": self._issue_token(uow, PrincipalType.MOBILE, device_id), "token_type": "bearer", "household_id": household.id}

    def login_mobile(self, body: dict[str, Any]) -> dict[str, str]:
        with self.uows() as uow:
            device = uow.identity.mobile(str(body.get("device_id", "")))
            if device is None or not password_matches(str(body.get("pin", "")), device.pin_hash): raise ServiceError(401, "invalid_pin", "Device ID or PIN is invalid")
            return {"access_token": self._issue_token(uow, PrincipalType.MOBILE, device.id), "token_type": "bearer", "household_id": device.household_id}

    def activate_agent(self, body: dict[str, Any]) -> dict[str, str]:
        required = ("agent_name", "camera_id", "software_version")
        if any(not isinstance(body.get(key), str) or not body[key].strip() for key in required): raise ServiceError(422, "invalid_agent_activation", f"Required fields: {', '.join(required)}")
        with self.uows() as uow:
            household = self._ensure_household(uow, str(body.get("installation_code", ""))); agent_id = str(uuid4())
            uow.agents.save_agent(AgentRecord(agent_id, household.id, body["agent_name"].strip(), body["camera_id"].strip(), body["software_version"].strip(), utc_now()))
            return {"agent_id": agent_id, "device_token": self._issue_token(uow, PrincipalType.AGENT, agent_id)}

    def authenticate(self, token: str, principal_type: PrincipalType) -> str:
        with self.uows() as uow:
            row = uow.identity.token(token_hash(token, self.security.token_pepper))
            if row is None or row.principal_type != principal_type: raise ServiceError(401, "unauthorized", "Valid bearer token required")
            return row.principal_id

    def _ensure_household(self, uow: ServerUnitOfWork, code: str) -> HouseholdRecord:
        installation = self.installations.find(code)
        if installation is None: raise ServiceError(401, "invalid_installation_code", "Installation code is invalid")
        household = uow.identity.household(installation.household_id)
        if household is None:
            household = HouseholdRecord(installation.household_id, installation.household_name, utc_now()); uow.identity.save_household(household)
        return household

    def _issue_token(self, uow: ServerUnitOfWork, principal_type: PrincipalType, principal_id: str) -> str:
        token = secrets.token_urlsafe(32); uow.identity.save_token(TokenRecord(token_hash(token, self.security.token_pepper), principal_type, principal_id, utc_now())); return token
