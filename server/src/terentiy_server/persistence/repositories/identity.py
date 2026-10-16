"""SQLAlchemy adapter persistent identity state."""
from __future__ import annotations

from sqlalchemy.orm import Session

from terentiy_server.application.repositories import HouseholdRecord, MobileRecord, TokenRecord
from terentiy_server.persistence.entities.identity import AccessToken, Household, MobileDevice


class SqlAlchemyIdentityRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def household(self, household_id: str) -> HouseholdRecord | None:
        row = self.session.get(Household, household_id)
        return HouseholdRecord(row.id, row.name, row.created_at) if row else None

    def save_household(self, record: HouseholdRecord) -> None:
        row = self.session.get(Household, record.id)
        if row is None:
            self.session.add(Household(id=record.id, name=record.name, created_at=record.created_at))
        else:
            row.name = record.name

    def mobile(self, device_id: str) -> MobileRecord | None:
        row = self.session.get(MobileDevice, device_id)
        return MobileRecord(row.id, row.household_id, row.pin_hash, row.created_at) if row else None

    def save_mobile(self, record: MobileRecord) -> None:
        self.session.merge(MobileDevice(id=record.id, household_id=record.household_id, pin_hash=record.pin_hash, created_at=record.created_at))

    def token(self, token_hash: str) -> TokenRecord | None:
        row = self.session.get(AccessToken, token_hash)
        return TokenRecord(row.token_hash, row.principal_type, row.principal_id, row.created_at) if row else None

    def save_token(self, record: TokenRecord) -> None:
        self.session.merge(AccessToken(token_hash=record.token_hash, principal_type=record.principal_type, principal_id=record.principal_id, created_at=record.created_at))
