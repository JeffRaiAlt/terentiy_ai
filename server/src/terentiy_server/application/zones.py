"""Use-cases критических зон и обработка результата ML-кадра."""
from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from terentiy_server.application.common import ServiceError, as_utc, parse_uuid, utc_iso, utc_now
from terentiy_server.application.repositories import BindingRecord, BindingSessionRecord, FrameRecord, ZoneRecord, ZoneRepository, ZoneRuleRecord
from terentiy_server.application.zone_view import REDRAW, zone_view_status
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory
from terentiy_server.config.settings import HttpConfig, ZoneBindingConfig
from terentiy_server.domain.zones import InvalidZone, contains, parse_polygon, support_points

ACTIVE = ("waiting_for_frame", "waiting_for_person", "collecting")

MAX_RULES_PER_ZONE = 5
RULE_TRIGGERS = ("enter", "exit")
# Включение без rules: тревога при занятости зоны, круглосуточно, без задержки.
DEFAULT_RULES: list[dict[str, Any]] = [{"trigger": "enter"}]
_HHMM = re.compile(r"^([01][0-9]|2[0-3]):[0-5][0-9]$")


def _fields(body: dict[str, Any], required: set[str]) -> None:
    unknown, missing = set(body) - required, required - set(body)
    if unknown or missing:
        raise ServiceError(422, "invalid_request", "invalid request fields")


def _optional_fields(body: dict[str, Any], required: set[str], optional: set[str]) -> None:
    unknown, missing = set(body) - required - optional, required - set(body)
    if unknown or missing:
        raise ServiceError(422, "invalid_request", "invalid request fields")


def _name(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 40:
        raise ServiceError(422, "invalid_zone", "name must contain from 1 to 40 characters")
    return value.strip()


def _revision(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ServiceError(422, "invalid_request", "revision must be a positive integer")
    return value


def _schedule(value: object) -> tuple[str, str, str]:
    if not isinstance(value, dict) or set(value) != {"from", "to", "time_zone"}:
        raise ServiceError(422, "invalid_zone", "schedule must contain from, to and time_zone")
    start, end, time_zone = value["from"], value["to"], value["time_zone"]
    if not isinstance(start, str) or not isinstance(end, str) or not _HHMM.match(start) or not _HHMM.match(end):
        raise ServiceError(422, "invalid_zone", "schedule time must be HH:MM")
    if start == end:
        raise ServiceError(422, "invalid_zone", "schedule from and to must differ")
    try:
        if not isinstance(time_zone, str) or not time_zone:
            raise ZoneInfoNotFoundError(time_zone)
        ZoneInfo(time_zone)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ServiceError(422, "invalid_zone", "schedule time_zone must be an IANA time zone") from error
    return start, end, time_zone


def _rules(value: object, zone_id: str, existing: list[ZoneRuleRecord]) -> list[ZoneRuleRecord]:
    """Разобрать список правил целиком. ``rule_id`` прежнего правила сохраняет его идентичность."""
    if not isinstance(value, list) or len(value) > MAX_RULES_PER_ZONE:
        raise ServiceError(422, "invalid_zone", f"rules must be a list of at most {MAX_RULES_PER_ZONE} items")
    known = {rule.id for rule in existing}
    result: list[ZoneRuleRecord] = []
    for position, item in enumerate(value):
        if not isinstance(item, dict) or "trigger" not in item or set(item) - {"rule_id", "trigger", "schedule", "hold_seconds"}:
            raise ServiceError(422, "invalid_zone", "invalid rule fields")
        if item["trigger"] not in RULE_TRIGGERS:
            raise ServiceError(422, "invalid_zone", "rule trigger must be enter or exit")
        rule_id = item.get("rule_id")
        if "rule_id" in item and (not isinstance(rule_id, str) or rule_id not in known or any(rule.id == rule_id for rule in result)):
            raise ServiceError(422, "invalid_zone", "rule_id must reference an existing rule of this zone once")
        start = end = time_zone = None
        if "schedule" in item and item["schedule"] is not None:
            start, end, time_zone = _schedule(item["schedule"])
        hold = item.get("hold_seconds", 0)
        if not isinstance(hold, int) or isinstance(hold, bool) or not 0 <= hold <= 2147483647:
            raise ServiceError(422, "invalid_zone", "hold_seconds must be a non-negative 32-bit integer")
        result.append(ZoneRuleRecord(rule_id or str(uuid4()), zone_id, position, item["trigger"], start, end, time_zone, hold))
    return result


def _rule_json(rule: ZoneRuleRecord) -> dict[str, Any]:
    result: dict[str, Any] = {"rule_id": rule.id, "trigger": rule.trigger, "hold_seconds": rule.hold_seconds}
    if rule.active_from is not None:
        result["schedule"] = {"from": rule.active_from, "to": rule.active_to, "time_zone": rule.time_zone}
    return result


def _failure(item: BindingSessionRecord) -> tuple[str, str]:
    if not item.saw_frame:
        return "camera_unavailable", "No fresh analyzed frame arrived before the binding session expired"
    if (item.last_observation or {}).get("view_unavailable"):
        return "camera_view_changed", "Zone could not be located in the current camera view"
    if not item.saw_person:
        return "no_person_detected", "No person was detected in fresh camera frames"
    if not item.saw_support_point:
        return "no_reliable_support_point", "The server could not determine a reliable person support point"
    return "insufficient_inside_observations", "Not enough reliable support points were inside the zone"


def _expire(item: BindingSessionRecord, now: datetime) -> BindingSessionRecord:
    if item.state not in ACTIVE or as_utc(item.expires_at) > now:
        return item
    code, message = _failure(item)
    return replace(item, state="expired", failure_code=code, failure_message=message, finished_at=now)


def _refresh_binding_state(zones: ZoneRepository, zone: ZoneRecord, now: datetime) -> ZoneRecord:
    """Expire sessions and reconcile their zone in the caller's transaction."""
    has_active_session = False
    for item in zones.zone_active_binding_sessions(zone.id):
        current = _expire(item, now)
        if current != item:
            zones.save_binding_session(current)
        has_active_session = has_active_session or current.state in ACTIVE
    # A historical expired session must never reset a newer binding attempt.
    # This also repairs zones left in binding by the previous timeout handling.
    if zone.state == "binding" and not has_active_session:
        zone = replace(zone, state="draft", updated_at=now)
        zones.save_zone(zone)
    return zone


def expire_camera_bindings(zones: ZoneRepository, agent_id: str, camera_id: str, now: datetime) -> None:
    for zone in zones.camera_zones(agent_id, camera_id):
        _refresh_binding_state(zones, zone, now)


class SqlAlchemyZoneFrameService:
    """Изменяет binding-сессии через репозиторий текущей worker-транзакции."""

    def __init__(self, config: ZoneBindingConfig) -> None:
        self.config = config

    def process(
        self, frame: FrameRecord, analysis: dict[str, Any], zones: ZoneRepository,
        projections: dict[str, list[list[float]]] | None = None,
    ) -> None:
        now = utc_now()
        for item in zones.active_binding_sessions(frame.agent_id, frame.camera_id):
            zone = zones.zone(item.zone_id)
            if zone is not None:
                zone = _refresh_binding_state(zones, zone, now)
            item = _expire(item, now)
            if item.state not in ACTIVE or as_utc(frame.captured_at) < as_utc(item.started_at):
                zones.save_binding_session(item)
                continue
            if item.last_frame_captured_at and as_utc(frame.captured_at) <= as_utc(item.last_frame_captured_at):
                zones.save_binding_session(item)
                continue
            if zone is None or zone.version != item.zone_version:
                zones.save_binding_session(replace(item, state="failed", failure_code="zone_version_changed", failure_message="Zone changed while the binding session was active", finished_at=now))
                if zone is not None:
                    _refresh_binding_state(zones, zone, now)
                continue
            polygon = zone.polygon if projections is None else projections.get(zone.id)
            if polygon is None:
                zones.save_binding_session(replace(
                    item, saw_frame=True, last_frame_captured_at=frame.captured_at,
                    accepted_observations=0, last_observation={"view_unavailable": True},
                ))
                continue
            item = replace(item, saw_frame=True, last_frame_captured_at=frame.captured_at)
            saw_person, candidates = support_points(analysis, frame.width, frame.height)
            item = replace(item, saw_person=item.saw_person or saw_person)
            if not candidates:
                observation = item.last_observation
                if observation and observation.get("view_unavailable"):
                    item = replace(item, last_observation=None)
                zones.save_binding_session(replace(item, state="waiting_for_person"))
                continue
            observed = [(point, quality, contains(point, polygon)) for point, quality in candidates]
            point, quality, inside = next((value for value in observed if value[1] == "full" and value[2]), observed[0])
            accepted = item.accepted_observations + int(quality == "full" and inside)
            item = replace(item, state="collecting", saw_support_point=True, accepted_observations=accepted, last_observation={"captured_at": utc_iso(frame.captured_at), "frame_id": frame.id, "media_id": frame.media_id, "point": point, "quality": quality, "in_zone": inside, "polygon": polygon})
            if accepted < item.required_observations:
                zones.save_binding_session(item)
                continue
            binding_id = str(uuid4())
            zones.save_binding(BindingRecord(binding_id, zone.id, zone.version, now, frame.id, accepted, self.config.evaluator_version))
            zones.save_binding_session(replace(item, state="bound", binding_id=binding_id, finished_at=now))
            zones.save_zone(replace(zone, state="bound", updated_at=now))


class SqlAlchemyZoneService:
    def __init__(self, uows: UnitOfWorkFactory, config: ZoneBindingConfig, http: HttpConfig) -> None:
        self.uows, self.config, self.http = uows, config, http

    @staticmethod
    def _mobile_household(uow: ServerUnitOfWork, mobile_id: str) -> str:
        mobile = uow.identity.mobile(mobile_id)
        if mobile is None:
            raise ServiceError(401, "unauthorized", "Mobile device is not registered")
        return mobile.household_id

    def _camera(self, uow: ServerUnitOfWork, mobile_id: str, agent_id: str, camera_id: str) -> None:
        agent = uow.agents.agent(agent_id)
        if agent is None or agent.household_id != self._mobile_household(uow, mobile_id) or agent.camera_id != camera_id:
            raise ServiceError(404, "agent_not_found", "Agent or camera was not found")

    def _zone(self, uow: ServerUnitOfWork, mobile_id: str, agent_id: str, camera_id: str, zone_id: str) -> ZoneRecord:
        self._camera(uow, mobile_id, agent_id, camera_id)
        uow.monitoring.lock_camera(agent_id)
        zone = uow.zones.zone(zone_id)
        if zone is None or zone.agent_id != agent_id or zone.camera_id != camera_id:
            raise ServiceError(404, "zone_not_found", "Zone was not found")
        return _refresh_binding_state(uow.zones, zone, utc_now())

    def _frame(self, uow: ServerUnitOfWork, agent_id: str, camera_id: str, frame_id: object) -> FrameRecord:
        frame = uow.frames.frame(parse_uuid(frame_id, "reference_frame_id"))
        if frame is None or frame.agent_id != agent_id or frame.camera_id != camera_id or utc_now() - as_utc(frame.received_at or frame.captured_at) > timedelta(seconds=self.http.agent_offline_after_seconds):
            raise ServiceError(422, "invalid_reference_frame", "reference_frame_id is not a current frame of this camera")
        return frame

    @staticmethod
    def _zone_json(
        uow: ServerUnitOfWork, zone: ZoneRecord, view: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if view is None:
            view = uow.monitoring.camera_state(zone.agent_id).get("zone_view", {})
        return {"zone_id": zone.id, "agent_id": zone.agent_id, "camera_id": zone.camera_id, "name": zone.name, "polygon": zone.polygon, "reference_frame_id": zone.reference_frame_id, "reference_media_id": zone.reference_media_id, "state": zone.state, "version": zone.version, "revision": zone.revision, "enabled": zone.enabled, "enabled_at": utc_iso(zone.enabled_at) if zone.enabled_at else None, "rules": [_rule_json(rule) for rule in uow.zones.zone_rules(zone.id)], "view_status": zone_view_status(view, zone), "created_at": utc_iso(zone.created_at), "updated_at": utc_iso(zone.updated_at)}

    def _session_json(self, zones: ZoneRepository, item: BindingSessionRecord) -> dict[str, Any]:
        binding = zones.binding(item.binding_id) if item.binding_id else None
        observation = item.last_observation
        if observation and observation.get("view_unavailable"):
            observation = None
        return {"binding_session_id": item.id, "recommended_stand_seconds": self.config.recommended_stand_seconds, "zone_id": item.zone_id, "zone_version": item.zone_version, "state": item.state, "started_at": utc_iso(item.started_at), "expires_at": utc_iso(item.expires_at), "progress": {"accepted_observations": item.accepted_observations, "required_observations": item.required_observations, "last_observation": observation}, "binding": None if binding is None else {"binding_id": binding.id, "zone_id": binding.zone_id, "zone_version": binding.zone_version, "bound_at": utc_iso(binding.bound_at), "validated_frame_id": binding.validated_frame_id, "accepted_observations": binding.accepted_observations, "evaluator_version": binding.evaluator_version}, "failure": None if item.failure_code is None else {"code": item.failure_code, "message": item.failure_message}}

    def list_zones(self, mobile_id: str, agent_id: str, camera_id: str) -> dict[str, list[dict[str, Any]]]:
        with self.uows() as uow:
            self._camera(uow, mobile_id, agent_id, camera_id)
            uow.monitoring.lock_camera(agent_id)
            now = utc_now()
            view = uow.monitoring.camera_state(agent_id).get("zone_view", {})
            return {"items": [
                self._zone_json(uow, _refresh_binding_state(uow.zones, zone, now), view)
                for zone in uow.zones.camera_zones(agent_id, camera_id)
            ]}

    def get_zone(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str) -> dict[str, Any]:
        with self.uows() as uow:
            return self._zone_json(uow, self._zone(uow, mobile_id, agent_id, camera_id, zone_id))

    def create_zone(self, mobile_id: str, agent_id: str, camera_id: str, body: dict[str, Any]) -> dict[str, Any]:
        _optional_fields(body, {"name", "polygon", "reference_frame_id"}, {"rules"})
        name = _name(body["name"])
        try:
            polygon = parse_polygon(body["polygon"])
        except InvalidZone as error:
            raise ServiceError(422, "invalid_zone", str(error)) from error
        zone_id = str(uuid4())
        rules = _rules(body.get("rules", []), zone_id, [])
        with self.uows() as uow:
            self._camera(uow, mobile_id, agent_id, camera_id)
            uow.monitoring.lock_camera(agent_id)
            if len(uow.zones.camera_zones(agent_id, camera_id)) >= self.config.max_zones_per_camera:
                raise ServiceError(422, "zone_limit_reached", "Maximum number of zones for this camera was reached")
            frame, now = self._frame(uow, agent_id, camera_id, body["reference_frame_id"]), utc_now()
            zone = ZoneRecord(zone_id, agent_id, camera_id, name, polygon, frame.id, frame.media_id, "draft", 1, now, now)
            uow.zones.save_zone(zone)
            uow.zones.replace_zone_rules(zone.id, rules)
            return self._zone_json(uow, zone)

    def update_zone(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Полная перерисовка (PUT), выключающая наблюдение и сбрасывающая привязку."""
        _fields(body, {"name", "polygon", "reference_frame_id", "version"})
        if not isinstance(body["version"], int):
            raise ServiceError(422, "invalid_zone", "invalid name or version")
        name = _name(body["name"])
        try:
            polygon = parse_polygon(body["polygon"])
        except InvalidZone as error:
            raise ServiceError(422, "invalid_zone", str(error)) from error
        with self.uows() as uow:
            zone = self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            if zone.version != body["version"]:
                raise ServiceError(409, "zone_version_conflict", "Zone version is no longer current")
            if uow.zones.zone_active_binding_sessions(zone.id):
                raise ServiceError(409, "zone_binding_in_progress", "Cancel or finish the active binding session first")
            frame = self._frame(uow, agent_id, camera_id, body["reference_frame_id"])
            uow.zones.delete_zone_binding(zone.id)
            zone = replace(zone, name=name, polygon=polygon, reference_frame_id=frame.id, reference_media_id=frame.media_id, version=zone.version + 1, revision=zone.revision + 1, state="draft", enabled=False, enabled_at=None, updated_at=utc_now())
            uow.zones.save_zone(zone)
            return self._zone_json(uow, zone)

    def patch_zone(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Частичная правка зоны с проверкой ``revision``.

        Меняется только то, что передано. ``polygon`` и ``reference_frame_id``
        передаются вместе: это перерисовка, она требует текущего кадра камеры,
        поднимает ``version`` и сбрасывает привязку. Имя и правила
        привязку не трогают и допустимы во время сессии привязки. ``rules``
        заменяет список правил целиком.
        """
        _optional_fields(body, {"revision"}, {"name", "polygon", "reference_frame_id", "rules"})
        _revision(body["revision"])
        redraw = "polygon" in body or "reference_frame_id" in body
        if redraw and not ("polygon" in body and "reference_frame_id" in body):
            raise ServiceError(422, "invalid_zone", "polygon and reference_frame_id must be sent together")
        name = _name(body["name"]) if "name" in body else None
        polygon = None
        if redraw:
            try:
                polygon = parse_polygon(body["polygon"])
            except InvalidZone as error:
                raise ServiceError(422, "invalid_zone", str(error)) from error
        with self.uows() as uow:
            zone = self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            if zone.revision != body["revision"]:
                raise ServiceError(409, "zone_revision_conflict", "Zone was changed since it was read")
            if set(body) == {"revision"}:
                return self._zone_json(uow, zone)
            now = utc_now()
            if redraw:
                if uow.zones.zone_active_binding_sessions(zone.id):
                    raise ServiceError(409, "zone_binding_in_progress", "Cancel or finish the active binding session first")
                frame = self._frame(uow, agent_id, camera_id, body["reference_frame_id"])
                uow.zones.delete_zone_binding(zone.id)
                zone = replace(zone, polygon=polygon, reference_frame_id=frame.id, reference_media_id=frame.media_id, version=zone.version + 1, state="draft", enabled=False, enabled_at=None)
            if "rules" in body:
                if zone.enabled:
                    raise ServiceError(409, "zone_monitoring_enabled", "Disable monitoring before editing rules")
                uow.zones.replace_zone_rules(zone.id, _rules(body["rules"], zone.id, uow.zones.zone_rules(zone.id)))
            zone = replace(
                zone,
                name=zone.name if name is None else name,
                revision=zone.revision + 1,
                updated_at=now,
            )
            uow.zones.save_zone(zone)
            return self._zone_json(uow, zone)

    def enable_monitoring(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        _optional_fields(body, {"revision"}, {"rules"})
        _revision(body["revision"])
        with self.uows() as uow:
            zone = self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            if zone.revision != body["revision"]:
                raise ServiceError(409, "zone_revision_conflict", "Zone was changed since it was read")
            if zone.state != "bound":
                raise ServiceError(409, "zone_not_bound", "Bind the zone before enabling monitoring")
            view = uow.monitoring.camera_state(agent_id).get("zone_view", {})
            if zone_view_status(view, zone) == REDRAW:
                raise ServiceError(409, "camera_view_changed", "Redraw the zone on the current camera view")
            if zone.enabled:
                raise ServiceError(409, "zone_monitoring_enabled", "Zone monitoring is already enabled")
            rules = _rules(body.get("rules", DEFAULT_RULES), zone.id, uow.zones.zone_rules(zone.id))
            if not rules:
                raise ServiceError(422, "invalid_zone", "Monitoring requires at least one rule")
            now = utc_now()
            zone = replace(zone, enabled=True, enabled_at=now, revision=zone.revision + 1, updated_at=now)
            uow.zones.save_zone(zone)
            uow.zones.replace_zone_rules(zone.id, rules)
            return self._zone_json(uow, zone)

    def disable_monitoring(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        _fields(body, {"revision"})
        _revision(body["revision"])
        with self.uows() as uow:
            zone = self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            if zone.revision != body["revision"]:
                raise ServiceError(409, "zone_revision_conflict", "Zone was changed since it was read")
            if zone.enabled:
                zone = replace(zone, enabled=False, enabled_at=None, revision=zone.revision + 1, updated_at=utc_now())
                uow.zones.save_zone(zone)
            return self._zone_json(uow, zone)

    def delete_zone(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str) -> None:
        with self.uows() as uow:
            self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            uow.zones.delete_zone(zone_id)

    def start_binding(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, body: dict[str, Any]) -> dict[str, Any]:
        _fields(body, {"zone_version"})
        if not isinstance(body["zone_version"], int) or body["zone_version"] < 1:
            raise ServiceError(422, "invalid_request", "zone_version must be positive integer")
        with self.uows() as uow:
            zone = self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            if zone.version != body["zone_version"]:
                raise ServiceError(409, "zone_version_conflict", "Zone version is no longer current")
            if zone.state == "bound":
                raise ServiceError(409, "zone_already_bound", "Zone is already bound")
            now = utc_now()
            if uow.zones.zone_active_binding_sessions(zone.id):
                raise ServiceError(409, "zone_binding_in_progress", "A binding session is already active")
            item = BindingSessionRecord(str(uuid4()), zone.id, zone.version, "waiting_for_frame", now, now + timedelta(seconds=self.config.session_timeout_seconds), self.config.required_observations, 0, None, None, False, False, False, None, None, None, None)
            zone = replace(zone, state="binding", updated_at=now)
            uow.zones.save_zone(zone)
            uow.zones.save_binding_session(item)
            return self._session_json(uow.zones, item)

    def get_binding(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, binding_session_id: str) -> dict[str, Any]:
        with self.uows() as uow:
            self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            item = uow.zones.binding_session(binding_session_id)
            if item is None or item.zone_id != zone_id:
                raise ServiceError(404, "binding_session_not_found", "Binding session was not found")
            return self._session_json(uow.zones, item)

    def cancel_binding(self, mobile_id: str, agent_id: str, camera_id: str, zone_id: str, binding_session_id: str) -> None:
        with self.uows() as uow:
            zone = self._zone(uow, mobile_id, agent_id, camera_id, zone_id)
            item = uow.zones.binding_session(binding_session_id)
            if item is None or item.zone_id != zone_id:
                raise ServiceError(404, "binding_session_not_found", "Binding session was not found")
            if item.state in ACTIVE:
                now = utc_now()
                uow.zones.save_binding_session(replace(item, state="cancelled", finished_at=now))
                uow.zones.save_zone(replace(zone, state="draft", updated_at=now))
