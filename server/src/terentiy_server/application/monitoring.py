"""Transactional monitoring orchestration and independent camera-loss watchdog."""
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4
import logging

from terentiy_server.application.common import as_utc, utc_iso, utc_now
from terentiy_server.application.common import RetryableDatabaseError
from terentiy_server.application.zone_view import ZoneViewTracker, warn_about_unavailable_views
from terentiy_server.application.zones import expire_camera_bindings
from terentiy_server.application.monitoring_records import MonitoringEventRecord
from terentiy_server.application.monitoring_interruptions import reset_delays
from terentiy_server.application.observations import ObservationFactory
from terentiy_server.application.repositories import AgentRecord, FrameRecord, ZoneRecord, ZoneRuleRecord
from terentiy_server.application.unit_of_work import ServerUnitOfWork, UnitOfWorkFactory
from terentiy_server.config.settings import MonitoringConfig
from terentiy_server.domain.monitoring import BoundaryPolicy, Observation, RuleSpec, ZoneEvaluator, utc_datetime


def camera_unavailable(uow: ServerUnitOfWork, agent_id: str) -> bool:
    status = uow.agents.status(agent_id)
    return status is not None and not all(status.get(name, False) for name in ("agent_online", "camera_connected", "stream_active"))


class ZoneMonitoringProcessor:
    def __init__(self, config: MonitoringConfig, view_tracker: ZoneViewTracker | None = None) -> None:
        self.config = config
        self.view_tracker = view_tracker
        self.generation = str(uuid4())
        self.observations = ObservationFactory()
        self.evaluator = ZoneEvaluator(
            BoundaryPolicy(config.zone_boundary_margin_percent), config.zone_exit_confirmation_frames,
        )
        self.zone_alert_cooldown = timedelta(seconds=config.zone_alert_cooldown_seconds)

    def process(
        self, frame: FrameRecord, analysis: dict[str, Any], uow: ServerUnitOfWork,
    ) -> dict[str, list[list[float]]] | None:
        projections = {} if self.view_tracker is not None else None
        uow.monitoring.lock_camera(frame.agent_id)
        state = uow.monitoring.camera_state(frame.agent_id)
        captured, now = as_utc(frame.captured_at), utc_now()
        if captured > now + timedelta(seconds=self.config.observation_timeout_seconds):
            return projections
        if state.get("last_captured_at") and captured <= utc_datetime(state["last_captured_at"]):
            return projections
        capture_gap = state.get("last_captured_at") and (captured - utc_datetime(state["last_captured_at"])).total_seconds() > self.config.observation_timeout_seconds
        self._restart_if_needed(state, now)
        state["last_captured_at"] = utc_iso(captured)
        stale = now - captured > timedelta(seconds=self.config.observation_timeout_seconds)
        cutoff = state.get("observation_cutoff_at")
        stale = stale or (cutoff is not None and captured < utc_datetime(cutoff))
        gap = state.get("last_result_at") and now - utc_datetime(state["last_result_at"]) > timedelta(seconds=self.config.observation_timeout_seconds)
        if gap or capture_gap:
            reset_delays(state)
        if stale or camera_unavailable(uow, frame.agent_id):
            reset_delays(state)
        else:
            observation = self.observations.from_frame(frame, analysis)
            self._record_observation(state, observation, now)
            camera_zones = uow.zones.camera_zones(frame.agent_id, frame.camera_id)
            if self.view_tracker is not None:
                if gap or capture_gap:
                    for record in state.get("zone_view", {}).get("zones", {}).values():
                        record.pop("recovery_frames", None)
                        record.pop("outside_frames", None)
                projections = self.view_tracker.project(frame, analysis, camera_zones, state, uow, now)
            self._zones(frame, observation, state, uow, camera_zones, projections)
        uow.monitoring.save_camera_state(frame.agent_id, state)
        return projections

    def _restart_if_needed(self, state: dict[str, Any], now: datetime) -> None:
        if state.get("generation") != self.generation:
            reset_delays(state)
            state["generation"] = self.generation
            state.setdefault("loss_since", utc_iso(now))

    @staticmethod
    def _record_observation(state: dict[str, Any], observation: Observation, now: datetime) -> None:
        state["last_result_at"] = utc_iso(now)
        if observation.people_present:
            state["loss_since"] = utc_iso(now)
            state["loss_notified"] = False
        else:
            state.setdefault("loss_since", utc_iso(now))

    def _zones(
        self, frame: FrameRecord, observation: Observation, state: dict[str, Any], uow: ServerUnitOfWork,
        camera_zones: list[ZoneRecord], projections: dict[str, list[list[float]]] | None,
    ) -> None:
        zones = state.setdefault("zones", {})
        enabled = [zone for zone in camera_zones if zone.enabled and zone.state == "bound"]
        active_ids = {zone.id for zone in enabled}
        for zone_id in list(zones):
            if zone_id not in active_ids:
                del zones[zone_id]

        last_alerts = state.setdefault("zone_last_alerts", {})
        existing_ids = {zone.id for zone in camera_zones}
        for zone_id in last_alerts.keys() - existing_ids:
            del last_alerts[zone_id]

        for zone in enabled:
            if zone.enabled_at is None or observation.captured_at < as_utc(zone.enabled_at):
                continue
            polygon = zone.polygon if projections is None else projections.get(zone.id)
            if polygon is None:
                episode = zones.get(zone.id, {}).get("episode", {})
                episode.pop("timers", None)
                episode.pop("outside_frames", None)
                continue
            last_alert = last_alerts.get(zone.id)
            allow_alert = last_alert is None or observation.captured_at - utc_datetime(last_alert) >= self.zone_alert_cooldown
            if self._evaluate_zone(zone, frame, observation, zones, uow, polygon, allow_alert=allow_alert):
                last_alerts[zone.id] = utc_iso(observation.captured_at)

    def _evaluate_zone(
        self, zone: ZoneRecord, frame: FrameRecord, observation: Observation,
        states: dict[str, Any], uow: ServerUnitOfWork, polygon: list[list[float]], *, allow_alert: bool,
    ) -> bool:
        rules = uow.zones.zone_rules(zone.id)
        signature = [zone.version, utc_iso(zone.enabled_at), [rule.__dict__ for rule in rules]]
        current = states.setdefault(zone.id, {})
        if current.get("signature") != signature:
            current.clear()
            current.update(signature=signature, episode={})
        specs = [self._rule(rule) for rule in rules]
        matched = self.evaluator.evaluate(polygon, specs, current["episode"], observation, allow_alert=allow_alert)
        if not matched:
            return False
        trigger = next(rule.trigger for rule in rules if rule.id in matched)
        agent = uow.agents.agent(frame.agent_id)
        payload = {"zone_id": zone.id, "zone_name": zone.name, "trigger": trigger, "rule_ids": matched, "frame_id": frame.id, "frame_media_id": frame.media_id}
        uow.monitoring.save_event(MonitoringEventRecord(str(uuid4()), agent.household_id, frame.agent_id, frame.camera_id, "zone", observation.captured_at, payload))
        return True

    @staticmethod
    def _rule(rule: ZoneRuleRecord) -> RuleSpec:
        return RuleSpec(rule.id, rule.trigger, rule.hold_seconds, rule.active_from, rule.active_to, rule.time_zone)


class DetectionLossWatchdog:
    def __init__(self, uows: UnitOfWorkFactory, config: MonitoringConfig) -> None:
        self.uows, self.config = uows, config

    def tick(self) -> None:
        with self.uows() as uow:
            cameras = uow.monitoring.cameras()
        for camera in cameras:
            try:
                with self.uows() as uow:
                    self._camera(camera, uow, utc_now())
            except RetryableDatabaseError:
                logging.getLogger(__name__).warning("Camera busy; retrying next tick | agent_id=%s", camera.id)

    def _camera(self, camera: AgentRecord, uow: ServerUnitOfWork, now: datetime) -> None:
        if not uow.monitoring.try_lock_camera(camera.id):
            return
        expire_camera_bindings(uow.zones, camera.id, camera.camera_id, now)
        state = uow.monitoring.camera_state(camera.id)
        view = state.get("zone_view", {})
        if any(record.get("unavailable_since") for record in view.get("zones", {}).values()):
            zones = uow.zones.camera_zones(camera.id, camera.camera_id)
            warn_about_unavailable_views(view, zones, uow, now, self.config)
        state.setdefault("loss_since", utc_iso(now))
        last_result = state.get("last_result_at")
        unavailable = camera_unavailable(uow, camera.id)
        if unavailable or not last_result or (now - utc_datetime(last_result)).total_seconds() > self.config.observation_timeout_seconds:
            reset_delays(state)
        deadline = utc_datetime(state["loss_since"]) + timedelta(seconds=self.config.detection_loss_timeout_seconds)
        if not state.get("loss_notified", False) and now >= deadline:
            payload = {"timeout_seconds": self.config.detection_loss_timeout_seconds}
            uow.monitoring.save_event(MonitoringEventRecord(str(uuid4()), camera.household_id, camera.id, camera.camera_id, "detection_lost", deadline, payload))
            state["loss_notified"] = True
        uow.monitoring.save_camera_state(camera.id, state)
