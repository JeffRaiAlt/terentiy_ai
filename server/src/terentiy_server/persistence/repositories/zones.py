"""SQLAlchemy adapter critical zones and their binding state."""
from __future__ import annotations

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from terentiy_server.application.common import ServiceError
from terentiy_server.application.repositories import BindingRecord, BindingSessionRecord, ZoneRecord, ZoneRuleRecord
from terentiy_server.persistence.entities.zones import Zone, ZoneBinding, ZoneBindingSession, ZoneRule


ACTIVE = ("waiting_for_frame", "waiting_for_person", "collecting")


def _zone(row: Zone) -> ZoneRecord:
    return ZoneRecord(row.id, row.agent_id, row.camera_id, row.name, row.polygon_json, row.reference_frame_id, row.reference_media_id, row.state, row.version, row.created_at, row.updated_at, row.enabled, row.revision, row.enabled_at)


def _rule(row: ZoneRule) -> ZoneRuleRecord:
    return ZoneRuleRecord(row.id, row.zone_id, row.position, row.trigger_kind, row.active_from, row.active_to, row.time_zone, row.hold_seconds)


def _session(row: ZoneBindingSession) -> BindingSessionRecord:
    return BindingSessionRecord(row.id, row.zone_id, row.zone_version, row.state, row.started_at, row.expires_at, row.required_observations, row.accepted_observations, row.last_frame_captured_at, row.last_observation_json, row.saw_frame, row.saw_person, row.saw_support_point, row.binding_id, row.failure_code, row.failure_message, row.finished_at)


def _binding(row: ZoneBinding) -> BindingRecord:
    return BindingRecord(row.id, row.zone_id, row.zone_version, row.bound_at, row.validated_frame_id, row.accepted_observations, row.evaluator_version)


class SqlAlchemyZoneRepository:
    def __init__(self, session: Session) -> None:
        self.session = session
        self._loaded_zones: dict[str, ZoneRecord] = {}

    def _remember_zone(self, row: Zone) -> ZoneRecord:
        record = _zone(row)
        self._loaded_zones.setdefault(record.id, record)
        return record

    def zone(self, zone_id: str) -> ZoneRecord | None:
        row = self.session.get(Zone, zone_id)
        return self._remember_zone(row) if row else None

    def camera_zones(self, agent_id: str, camera_id: str) -> list[ZoneRecord]:
        return [self._remember_zone(row) for row in self.session.scalars(select(Zone).where(Zone.agent_id == agent_id, Zone.camera_id == camera_id).order_by(Zone.created_at))]

    def save_zone(self, record: ZoneRecord) -> None:
        previous = self._loaded_zones.get(record.id)
        if previous is None:
            previous = self.zone(record.id)
        values = dict(agent_id=record.agent_id, camera_id=record.camera_id, name=record.name, polygon_json=record.polygon, reference_frame_id=record.reference_frame_id, reference_media_id=record.reference_media_id, state=record.state, version=record.version, created_at=record.created_at, updated_at=record.updated_at, enabled=record.enabled, revision=record.revision, enabled_at=record.enabled_at)
        if previous is None:
            self.session.add(Zone(id=record.id, **values))
        else:
            # Compare and write in one SQL statement. Worker binding updates do
            # not change revision, so also compare their state and timestamp.
            result = self.session.execute(
                update(Zone).where(
                    Zone.id == record.id,
                    Zone.revision == previous.revision,
                    Zone.version == previous.version,
                    Zone.state == previous.state,
                    Zone.updated_at == previous.updated_at,
                ).values(**values).execution_options(synchronize_session="fetch")
            )
            if result.rowcount != 1:
                raise ServiceError(409, "zone_revision_conflict", "Zone was changed since it was read")
        self._loaded_zones[record.id] = record

    def delete_zone(self, zone_id: str) -> None:
        self.session.execute(delete(Zone).where(Zone.id == zone_id))

    def zone_rules(self, zone_id: str) -> list[ZoneRuleRecord]:
        return [_rule(row) for row in self.session.scalars(select(ZoneRule).where(ZoneRule.zone_id == zone_id).order_by(ZoneRule.position))]

    def replace_zone_rules(self, zone_id: str, rules: list[ZoneRuleRecord]) -> None:
        # Удаление выполняется до вставки: позиции и сохранённые rule_id уникальны.
        self.session.execute(delete(ZoneRule).where(ZoneRule.zone_id == zone_id))
        self.session.flush()
        for rule in rules:
            self.session.add(ZoneRule(id=rule.id, zone_id=zone_id, position=rule.position, trigger_kind=rule.trigger, active_from=rule.active_from, active_to=rule.active_to, time_zone=rule.time_zone, hold_seconds=rule.hold_seconds))

    def binding_session(self, session_id: str) -> BindingSessionRecord | None:
        row = self.session.get(ZoneBindingSession, session_id)
        return _session(row) if row else None

    def active_binding_sessions(self, agent_id: str, camera_id: str) -> list[BindingSessionRecord]:
        query = select(ZoneBindingSession).join(Zone, Zone.id == ZoneBindingSession.zone_id).where(Zone.agent_id == agent_id, Zone.camera_id == camera_id, ZoneBindingSession.state.in_(ACTIVE))
        return [_session(row) for row in self.session.scalars(query)]

    def zone_active_binding_sessions(self, zone_id: str) -> list[BindingSessionRecord]:
        return [_session(row) for row in self.session.scalars(select(ZoneBindingSession).where(ZoneBindingSession.zone_id == zone_id, ZoneBindingSession.state.in_(ACTIVE)))]

    def save_binding_session(self, record: BindingSessionRecord) -> None:
        self.session.merge(ZoneBindingSession(id=record.id, zone_id=record.zone_id, zone_version=record.zone_version, state=record.state, started_at=record.started_at, expires_at=record.expires_at, required_observations=record.required_observations, accepted_observations=record.accepted_observations, last_frame_captured_at=record.last_frame_captured_at, last_observation_json=record.last_observation, saw_frame=record.saw_frame, saw_person=record.saw_person, saw_support_point=record.saw_support_point, binding_id=record.binding_id, failure_code=record.failure_code, failure_message=record.failure_message, finished_at=record.finished_at))

    def delete_zone_binding(self, zone_id: str) -> None:
        # Redrawing invalidates the whole binding history for this zone.
        self.session.execute(delete(ZoneBindingSession).where(ZoneBindingSession.zone_id == zone_id))
        self.session.execute(delete(ZoneBinding).where(ZoneBinding.zone_id == zone_id))

    def binding(self, binding_id: str) -> BindingRecord | None:
        row = self.session.get(ZoneBinding, binding_id)
        return _binding(row) if row else None

    def save_binding(self, record: BindingRecord) -> None:
        self.session.merge(ZoneBinding(id=record.id, zone_id=record.zone_id, zone_version=record.zone_version, bound_at=record.bound_at, validated_frame_id=record.validated_frame_id, accepted_observations=record.accepted_observations, evaluator_version=record.evaluator_version))
