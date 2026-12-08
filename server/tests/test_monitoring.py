from dataclasses import replace
import asyncio
from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import test_api_flow as flow
from terentiy_server.application.common import ServiceError
from terentiy_server.app import _watch_cameras
from terentiy_server.application.monitoring import DetectionLossWatchdog, ZoneMonitoringProcessor
from terentiy_server.application.notifications import MobileNotificationService
from terentiy_server.application.zone_view import ZoneViewTracker
from terentiy_server.application.worker import MlWorkerService
from terentiy_server.application.repositories import HouseholdRecord, MobileRecord
from terentiy_server.config.settings import MonitoringConfig
from terentiy_server.domain.monitoring import BoundaryPolicy, Observation, RuleSpec, ZoneEvaluator
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork
from terentiy_server.persistence.entities.zones import Zone, ZoneBinding, ZoneBindingSession
from sqlalchemy import select


POLYGON = [[0.2, 0.6], [0.8, 0.6], [0.8, 0.95], [0.2, 0.95]]
POSE = {"people": [{"bbox_xyxy": [35, 20, 65, 85]}], "poses": [{"bbox_xyxy": [35, 20, 65, 85], "keypoints": [{"name": "left_ankle", "x": 45, "y": 80, "confidence": 0.9}, {"name": "right_ankle", "x": 55, "y": 80, "confidence": 0.9}]}]}


class ZoneEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
        self.evaluator = ZoneEvaluator(BoundaryPolicy(3), exit_confirmation_frames=2)
        self.state = {}

    def observe(self, seconds: float, rules: list[RuleSpec], x: float | None = 0.5, reliable: bool = True) -> list[str]:
        observation = Observation(self.now + timedelta(seconds=seconds), 100, 100, x is not None, [] if x is None else [{"x": x, "y": 0.8}], reliable)
        return self.evaluator.evaluate(POLYGON, rules, self.state, observation)

    def test_dwell_and_one_alarm_until_empty_then_occupied(self) -> None:
        rules = [RuleSpec("a", "enter", 10), RuleSpec("b", "enter", 10)]
        self.assertEqual([], self.observe(0, rules))
        self.assertEqual([], self.observe(9, rules))
        self.assertEqual(["a", "b"], self.observe(10, rules))
        self.assertEqual([], self.observe(20, rules))
        self.assertEqual([], self.observe(21, rules, None))
        self.assertEqual([], self.observe(22, rules, None))
        self.assertEqual([], self.observe(23, rules))
        self.assertEqual(["a", "b"], self.observe(33, rules))

    def test_boundary_margin_is_relative_to_zone_and_immediate_entry(self) -> None:
        rules = [RuleSpec("enter", "enter", 0), RuleSpec("exit", "exit", 0)]
        self.assertEqual(["enter"], self.observe(0, rules))
        self.assertEqual([], self.observe(1, rules, 0.805))
        self.assertEqual([], self.observe(2, rules, 0.799))
        self.assertEqual([], self.observe(3, rules, 0.82))
        self.assertEqual(["exit"], self.observe(4, rules, 0.82))
        self.assertEqual([], self.observe(5, rules, 0.805))
        self.assertEqual(["enter"], self.observe(6, rules))

    def test_empty_frame_is_exit_but_unknown_resets_dwell(self) -> None:
        rules = [RuleSpec("exit", "exit", 5)]
        self.assertEqual([], self.observe(0, rules, None))
        self.observe(1, rules)
        self.observe(2, rules, None)
        self.assertEqual([], self.observe(6, rules, reliable=False))
        self.assertEqual([], self.observe(7, rules, None))
        self.assertEqual([], self.observe(8, rules, None))
        self.assertEqual([], self.observe(12, rules, None))
        self.assertEqual(["exit"], self.observe(13, rules, None))

    def test_schedule_expiration_and_next_day_reset_dwell(self) -> None:
        rules = [RuleSpec("a", "enter", 10, "12:00", "12:01", "UTC")]
        self.assertEqual([], self.observe(55, rules))
        self.assertEqual([], self.observe(61, rules))
        self.assertEqual([], self.observe(86400, rules))
        self.assertEqual(["a"], self.observe(86410, rules))

    def test_cross_midnight_and_overlapping_schedule_do_not_repeat(self) -> None:
        night = RuleSpec("night", "enter", 0, "22:00", "07:00", "Europe/Moscow")
        self.assertIsNone(night.window(self.now))
        self.assertEqual("2026-11-06", night.window(self.now.replace(hour=20)))
        self.assertEqual("2026-11-06", night.window(self.now.replace(day=7, hour=2)))
        self.assertIsNone(night.window(self.now.replace(day=7, hour=4)))
        rules = [RuleSpec("all", "enter", 0), RuleSpec("later", "enter", 0, "12:01", "13:00", "UTC")]
        self.assertEqual(["all"], self.observe(0, rules))
        self.assertEqual([], self.observe(60, rules))

    def test_always_active_exit_rule_does_not_block_new_enter_interval(self) -> None:
        rules = [RuleSpec("entry", "enter", 0, "12:00", "12:01", "UTC"), RuleSpec("exit", "exit", 0)]
        self.assertEqual(["entry"], self.observe(0, rules))
        self.assertEqual([], self.observe(61, rules))
        self.assertEqual(["entry"], self.observe(86400, rules))


class MonitoringIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flow = flow.ApiFlowTests()
        self.flow.setUp()
        self.addCleanup(self.flow.tearDown)
        self.flow._start_test_binding()
        self.flow._analyze_binding_frame(POSE)
        self.flow._analyze_binding_frame(POSE)
        self.uows = lambda: SqlAlchemyUnitOfWork(self.flow.sessions)
        self.notifications = MobileNotificationService(self.uows)
        self.base = datetime.now(timezone.utc)
        with self.uows() as uow:
            self.reference = uow.frames.frame(self.flow.binding_reference_frame)
        self.processor = self.flow.jobs.monitoring

    def enable(self, rules: list[dict] | None = None) -> None:
        body = {"revision": 1}
        if rules is not None:
            body["rules"] = rules
        response = self.flow.client.post(f"{self.flow.binding_zone_url}/monitoring/enable", headers=self.flow.binding_headers, json=body)
        self.assertEqual(200, response.status_code, response.text)
        self.base = datetime.now(timezone.utc)

    def observe(self, seconds: float, analysis: dict | None = None) -> None:
        now = self.base + timedelta(seconds=seconds)
        frame = replace(self.reference, id=str(uuid4()), captured_at=now, received_at=now)
        with patch("terentiy_server.application.monitoring.utc_now", return_value=now):
            with self.uows() as uow:
                self.processor.process(frame, POSE if analysis is None else analysis, uow)

    def events(self) -> list[dict]:
        response = self.flow.client.get("/api/v1/mobile/events", headers=self.flow.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        return response.json()["items"]

    def test_first_detection_pipeline_and_per_device_acknowledgement(self) -> None:
        self.enable()
        self.flow._analyze_binding_frame(POSE)
        events = self.events()
        self.assertEqual(1, len(events))
        event = events[0]
        self.assertEqual(("zone", "Door", "enter"), (event["type"], event["zone_name"], event["trigger"]))
        self.assertEqual(events, self.events())
        ack = f"/api/v1/mobile/events/{event['event_id']}/acknowledgement"
        for _ in range(2):
            self.assertEqual(204, self.flow.client.post(ack, headers=self.flow.binding_headers).status_code)
        self.assertEqual([], self.events())
        with self.uows() as uow:
            uow.identity.save_mobile(MobileRecord("second", "house-1", "hash", self.base))
        self.assertEqual(1, len(self.notifications.pending("second")["items"]))
        self.notifications.acknowledge("second", event["event_id"])
        self.assertEqual([], self.notifications.pending("second")["items"])

    def test_camera_shift_pauses_zone_and_delivers_one_notification(self) -> None:
        self.enable()
        config = MonitoringConfig()
        tracker = ZoneViewTracker(self.flow.agents.storage, config)
        self.processor = ZoneMonitoringProcessor(config, tracker)

        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(None, True)):
            self.observe(1, POSE)
            self.observe(2, POSE)
            self.assertEqual([], self.events())
            self.observe(3, POSE)
            self.observe(4, POSE)
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(POLYGON, False)):
            self.observe(5, POSE)
            self.observe(6, POSE)
            self.observe(7, POSE)

        events = self.events()
        self.assertEqual(["camera_shifted"], [event["type"] for event in events])
        self.assertEqual([self.flow.binding_zone["zone_id"]], events[0]["zone_ids"])
        zones = self.flow.client.get(self.flow.binding_zones_url, headers=self.flow.binding_headers).json()["items"]
        self.assertEqual("redraw", zones[0]["view_status"])
        self.assertEqual(POLYGON, zones[0]["polygon"])
        self.assertEqual(1, zones[0]["version"])

    def test_unreliable_view_warns_even_when_person_remains_and_recovers(self) -> None:
        self.enable()
        config = MonitoringConfig(zone_view_unavailable_timeout_seconds=6)
        tracker = ZoneViewTracker(self.flow.agents.storage, config)
        self.processor = ZoneMonitoringProcessor(config, tracker)
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(None, False)):
            self.observe(1, POSE)
            self.observe(6, POSE)
            self.assertEqual([], self.events())
            self.observe(7, POSE)
            self.observe(9, POSE)
        self.assertEqual(["camera_view_unavailable"], [event["type"] for event in self.events()])
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(POLYGON, False)):
            self.observe(10, POSE)
            self.observe(11, POSE)
            self.assertEqual(["camera_view_unavailable"], [event["type"] for event in self.events()])
            self.observe(12, POSE)
        self.assertCountEqual(["camera_view_unavailable", "zone"], [event["type"] for event in self.events()])
        zone = self.flow.client.get(self.flow.binding_zone_url, headers=self.flow.binding_headers).json()
        self.assertEqual("ready", zone["view_status"])

    def test_brief_loss_does_not_require_redraw(self) -> None:
        self.enable()
        config = MonitoringConfig()
        tracker = ZoneViewTracker(self.flow.agents.storage, config)
        self.processor = ZoneMonitoringProcessor(config, tracker)
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(None, False)):
            for seconds in range(1, 5):
                self.observe(seconds, {})
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(POLYGON, False)):
            for seconds in range(5, 8):
                self.observe(seconds, {})
        self.assertEqual([], self.events())
        zone = self.flow.client.get(self.flow.binding_zone_url, headers=self.flow.binding_headers).json()
        self.assertEqual("ready", zone["view_status"])

    def test_watchdog_warns_when_no_more_frames_arrive_during_pause(self) -> None:
        self.enable()
        config = MonitoringConfig(zone_view_unavailable_timeout_seconds=6)
        tracker = ZoneViewTracker(self.flow.agents.storage, config)
        self.processor = ZoneMonitoringProcessor(config, tracker)
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(None, False)):
            self.observe(1, POSE)
        watchdog = DetectionLossWatchdog(self.uows, config)
        for seconds in (7, 8):
            with patch("terentiy_server.application.monitoring.utc_now", return_value=self.base + timedelta(seconds=seconds)):
                watchdog.tick()
        self.assertEqual(["camera_view_unavailable"], [event["type"] for event in self.events()])

    def test_monitoring_uses_projection_instead_of_reference_coordinates(self) -> None:
        self.enable()
        config = MonitoringConfig()
        tracker = ZoneViewTracker(self.flow.agents.storage, config)
        self.processor = ZoneMonitoringProcessor(config, tracker)
        shifted = [[0.52, 0.6], [0.9, 0.6], [0.9, 0.95], [0.52, 0.95]]
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(shifted, False)):
            self.observe(1, POSE)
        self.assertEqual([], self.events())
        with self.uows() as uow:
            saved = uow.monitoring.camera_state(self.reference.agent_id)["zone_view"]
        self.assertEqual(shifted, saved["zones"][self.flow.binding_zone["zone_id"]]["polygon"])

    def test_current_frame_returns_the_polygon_for_that_frame_and_zone_version(self) -> None:
        self.enable()
        config = MonitoringConfig()
        tracker = ZoneViewTracker(self.flow.agents.storage, config)
        self.flow.jobs.monitoring = ZoneMonitoringProcessor(config, tracker)
        projected = [[0.24, 0.6], [0.84, 0.6], [0.84, 0.95], [0.24, 0.95]]
        with patch.object(tracker, "_features", return_value=None), patch.object(tracker, "_polygon", return_value=(projected, False)):
            frame_id = self.flow._analyze_binding_frame({})

        url = self.flow.binding_zones_url.removesuffix("/zones") + "/current-frame"
        view = self.flow.client.get(url, headers=self.flow.binding_headers).json()
        zone_id = self.flow.binding_zone["zone_id"]
        self.assertEqual(frame_id, view["frame_id"])
        self.assertEqual({"version": 1, "polygon": projected}, view["zone_projections"][zone_id])
        self.assertEqual({"version": 1, "status": "ready"}, view["zone_view_statuses"][zone_id])

        redraw = self.flow.client.patch(self.flow.binding_zone_url, headers=self.flow.binding_headers, json={
            "reference_frame_id": frame_id, "polygon": POLYGON, "revision": 2,
        })
        self.assertEqual(200, redraw.status_code, redraw.text)
        view = self.flow.client.get(url, headers=self.flow.binding_headers).json()
        self.assertEqual({"version": 2, "polygon": POLYGON}, view["zone_projections"][zone_id])

    def test_redraw_frame_is_latest_even_if_worker_has_not_projected_it(self) -> None:
        self.enable()
        frame_id = self.flow._analyze_binding_frame({})
        with self.uows() as uow:
            uow.monitoring.save_camera_state(self.reference.agent_id, {"zone_view": {
                "frame_id": self.reference.id,
                "zones": {},
            }})
        url = self.flow.binding_zones_url.removesuffix("/zones") + "/current-frame"
        view = self.flow.client.get(url, headers=self.flow.binding_headers, params={"latest": True}).json()
        self.assertEqual(frame_id, view["frame_id"])
        self.assertEqual({}, view["zone_projections"])

    def test_cooldown_starts_at_first_alert_and_suppresses_reentry_without_deferring_it(self) -> None:
        self.processor = ZoneMonitoringProcessor(MonitoringConfig())
        self.enable()
        self.observe(5)
        first = self.events()[0]["event_id"]
        self.observe(6, {"people": []})
        self.observe(7)
        self.assertEqual([first], [event["event_id"] for event in self.events()])

        self.observe(8, {"people": []})
        self.observe(9, {"people": []})
        # At 60s from enable, the last alert is only 55s old.
        self.observe(60)
        self.assertEqual([first], [event["event_id"] for event in self.events()])

        self.processor = ZoneMonitoringProcessor(MonitoringConfig())
        self.observe(65)
        self.assertEqual([first], [event["event_id"] for event in self.events()])
        self.observe(66, {"people": []})
        self.observe(67, {"people": []})
        self.observe(68)
        self.assertEqual(2, len(self.events()))

    def test_cooldown_ends_exactly_60_seconds_after_alert(self) -> None:
        self.processor = ZoneMonitoringProcessor(MonitoringConfig())
        self.enable()
        self.observe(5)
        self.observe(63, {"people": []})
        self.observe(64, {"people": []})
        self.observe(65)
        self.assertEqual(2, len(self.events()))

    def test_dwell_deduplication_reentry_and_out_of_order(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}] * 2)
        self.observe(0)
        self.observe(9)
        self.assertEqual([], self.events())
        self.observe(10)
        self.assertEqual(1, len(self.events()))
        self.assertEqual(2, len(self.events()[0]["rule_ids"]))
        self.observe(11)
        self.observe(5, {"people": []})
        self.observe(12)
        self.assertEqual(1, len(self.events()))
        self.observe(13, {"people": []})
        self.observe(14, {"people": []})
        self.observe(15)
        self.observe(25)
        self.assertEqual(2, len(self.events()))

    def test_restart_resets_timers_but_preserves_notifications(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}])
        self.observe(0)
        self.observe(9)
        self.processor = ZoneMonitoringProcessor(MonitoringConfig(zone_alert_cooldown_seconds=0))
        self.observe(10)
        self.assertEqual([], self.events())
        self.observe(20)
        first = self.events()[0]["event_id"]
        self.processor = ZoneMonitoringProcessor(MonitoringConfig(zone_alert_cooldown_seconds=0))
        self.observe(21)
        self.assertEqual(first, self.events()[0]["event_id"])

    def test_watchdog_notifies_once_until_detection_recovers(self) -> None:
        watchdog = DetectionLossWatchdog(self.uows, MonitoringConfig())
        self.observe(0)
        self.observe(1, {"people": []})
        for seconds in (19, 20, 21, 30):
            with patch("terentiy_server.application.monitoring.utc_now", return_value=self.base + timedelta(seconds=seconds)):
                watchdog.tick()
            self.assertEqual(int(seconds >= 20), len(self.events()))
        self.observe(31)
        with patch("terentiy_server.application.monitoring.utc_now", return_value=self.base + timedelta(seconds=51)):
            watchdog.tick()
        self.assertEqual(2, len(self.events()))
        self.assertTrue(all(event["type"] == "detection_lost" for event in self.events()))

    def test_watchdog_expires_binding_without_frames_or_api_polling(self) -> None:
        created = self.flow.client.post(self.flow.binding_zones_url, headers=self.flow.binding_headers, json={"name": "Timeout", "polygon": POLYGON, "reference_frame_id": self.flow.binding_reference_frame}).json()
        url = self.flow.binding_zones_url + "/" + created["zone_id"]
        started = self.flow.client.post(url + "/binding-sessions", headers=self.flow.binding_headers, json={"zone_version": 1}).json()
        late = datetime.fromisoformat(started["started_at"].replace("Z", "+00:00")) + timedelta(seconds=65)
        watchdog = DetectionLossWatchdog(self.uows, MonitoringConfig())
        with patch("terentiy_server.application.monitoring.utc_now", return_value=late):
            watchdog.tick()
        with self.flow.sessions() as session:
            zone = session.get(Zone, created["zone_id"])
            binding = session.get(ZoneBindingSession, started["binding_session_id"])
            self.assertEqual("draft", zone.state)
            self.assertEqual("expired", binding.state)
            self.assertIsNotNone(binding.finished_at)

    def test_redraw_deletes_binding_history_for_put_and_patch(self) -> None:
        url, headers = self.flow.binding_zone_url, self.flow.binding_headers
        old_session = self.flow.binding_session["binding_session_id"]
        for method in ("put", "patch"):
            with self.subTest(method=method):
                zone = self.flow.client.get(url, headers=headers).json()
                payload = {"polygon": POLYGON, "reference_frame_id": self.flow.binding_reference_frame}
                if method == "put":
                    payload.update(name="Redrawn", version=zone["version"])
                else:
                    payload["revision"] = zone["revision"]
                response = getattr(self.flow.client, method)(url, headers=headers, json=payload)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual("draft", response.json()["state"])
                for operation in (self.flow.client.get, self.flow.client.delete):
                    self.assertEqual(404, operation(url + "/binding-sessions/" + old_session, headers=headers).status_code)
                with self.flow.sessions() as session:
                    self.assertEqual([], list(session.scalars(select(ZoneBindingSession).where(ZoneBindingSession.zone_id == zone["zone_id"]))))
                    self.assertEqual([], list(session.scalars(select(ZoneBinding).where(ZoneBinding.zone_id == zone["zone_id"]))))
                started = self.flow.client.post(url + "/binding-sessions", headers=headers, json={"zone_version": response.json()["version"]})
                self.assertEqual(201, started.status_code, started.text)
                old_session = started.json()["binding_session_id"]
                self.flow._analyze_binding_frame(POSE)
                self.flow._analyze_binding_frame(POSE)
                self.assertEqual("bound", self.flow.client.get(url, headers=headers).json()["state"])

    def test_version_mismatch_finishes_session_and_zone_in_same_transaction(self) -> None:
        url, headers = self.flow.binding_zone_url, self.flow.binding_headers
        redrawn = self.flow.client.put(url, headers=headers, json={"name": "Redrawn", "polygon": POLYGON, "reference_frame_id": self.flow.binding_reference_frame, "version": 1})
        self.assertEqual(200, redrawn.status_code, redrawn.text)
        started = self.flow.client.post(url + "/binding-sessions", headers=headers, json={"zone_version": 2}).json()
        # Exercise the defensive branch by simulating inconsistent stored versions.
        with self.flow.sessions.begin() as session:
            session.get(ZoneBindingSession, started["binding_session_id"]).zone_version = 1
        self.flow._analyze_binding_frame(POSE)
        # Inspect the DB directly: no GET reconciliation or watchdog pass.
        with self.flow.sessions() as session:
            zone = session.get(Zone, self.flow.binding_zone["zone_id"])
            binding = session.get(ZoneBindingSession, started["binding_session_id"])
            self.assertEqual("draft", zone.state)
            self.assertFalse(zone.enabled)
            self.assertEqual("failed", binding.state)
            self.assertEqual("zone_version_changed", binding.failure_code)
            self.assertIsNotNone(binding.finished_at)


    def test_camera_gap_resets_dwell_and_stale_frames_do_not_restore_it(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 40}])
        self.observe(0)
        self.observe(20)
        self.observe(55)
        self.assertEqual([], self.events())
        self.observe(75)
        self.observe(95)
        self.assertEqual(1, len(self.events()))

    def test_other_household_cannot_list_or_acknowledge_events(self) -> None:
        self.enable()
        self.observe(0)
        event_id = self.events()[0]["event_id"]
        with self.uows() as uow:
            uow.identity.save_household(HouseholdRecord("other", "Other", self.base))
            uow.identity.save_mobile(MobileRecord("stranger", "other", "hash", self.base))
        self.assertEqual([], self.notifications.pending("stranger")["items"])
        with self.assertRaises(ServiceError) as error:
            self.notifications.acknowledge("stranger", event_id)
        self.assertEqual(404, error.exception.status)

    def test_offline_camera_resets_dwell_and_recovery_starts_again(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}])
        self.observe(0)
        agent_id = self.reference.agent_id
        status = {"reported_at": self.base, "agent_online": False, "camera_connected": False, "stream_active": False, "queue_size": 0, "software_version": "test", "last_frame_at": self.base}
        with self.uows() as uow:
            uow.agents.save_status(agent_id, status)
        self.observe(9)
        status.update(agent_online=True, camera_connected=True, stream_active=True)
        with self.uows() as uow:
            uow.agents.save_status(agent_id, status)
        self.observe(10)
        self.assertEqual([], self.events())
        self.observe(20)
        self.assertEqual(1, len(self.events()))

    def test_stale_frame_cannot_trigger_or_recover_detection(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}])
        self.observe(0)
        frame = replace(self.reference, id=str(uuid4()), captured_at=self.base + timedelta(seconds=9))
        with patch("terentiy_server.application.monitoring.utc_now", return_value=self.base + timedelta(seconds=100)):
            with self.uows() as uow:
                self.processor.process(frame, POSE, uow)
        self.observe(101)
        self.assertEqual([], self.events())
        self.observe(111)
        self.assertEqual(1, len(self.events()))

    def test_event_creation_and_observation_checkpoint_roll_back_together(self) -> None:
        self.enable()
        frame = replace(self.reference, id=str(uuid4()), captured_at=self.base)
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            with self.uows() as uow:
                self.processor.process(frame, POSE, uow)
                raise RuntimeError("rollback")
        self.assertEqual([], self.events())
        self.observe(0)
        self.assertEqual(1, len(self.events()))

    def test_delivery_limit_and_authentication(self) -> None:
        self.enable()
        self.observe(0)
        for path in ("/api/v1/mobile/events", f"/api/v1/mobile/events/{self.events()[0]['event_id']}/acknowledgement"):
            response = self.flow.client.get(path) if path.endswith("events") else self.flow.client.post(path)
            self.assertEqual(401, response.status_code)
        for limit in (0, 501):
            response = self.flow.client.get(f"/api/v1/mobile/events?limit={limit}", headers=self.flow.binding_headers)
            self.assertEqual(422, response.status_code)
        response = self.flow.client.get("/api/v1/mobile/events?limit=1", headers=self.flow.binding_headers)
        self.assertEqual("no-store", response.headers["Cache-Control"])

    def test_event_keeps_zone_name_after_zone_deletion(self) -> None:
        self.enable()
        self.observe(0)
        original = self.events()[0]
        response = self.flow.client.patch(self.flow.binding_zone_url, headers=self.flow.binding_headers, json={"revision": 2, "name": "Renamed"})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(204, self.flow.client.delete(self.flow.binding_zone_url, headers=self.flow.binding_headers).status_code)
        self.assertEqual(original, self.events()[0])
        # A new delivery service reads the same durable event and acknowledgement.
        fresh_service = MobileNotificationService(self.uows)
        self.assertEqual(original["event_id"], fresh_service.pending("zone-phone")["items"][0]["event_id"])
        fresh_service.acknowledge("zone-phone", original["event_id"])
        self.assertEqual([], MobileNotificationService(self.uows).pending("zone-phone")["items"])

    def test_terminal_ml_failure_resets_dwell(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}])
        self.observe(0)
        response = self.flow.client.post(
            self.flow.binding_agent_url + "/frames", headers=self.flow.binding_agent_headers,
            data={"metadata": json.dumps({"frame_id": str(uuid4()), "camera_id": "door-camera", "captured_at": (self.base + timedelta(seconds=5)).isoformat(), "width": 100, "height": 100})},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertEqual(202, response.status_code, response.text)
        for _ in range(3):
            item = self.flow.jobs.claim_next()
            self.assertIsNotNone(item)
            self.flow.jobs.fail(item, "inference failed")
        self.assertIsNone(self.flow.jobs.claim_next())
        self.observe(10)
        self.assertEqual([], self.events())
        self.observe(20)
        self.assertEqual(1, len(self.events()))

    def _enqueue_fall_frame(self) -> str:
        frame_id = str(uuid4())
        response = self.flow.client.post(
            self.flow.binding_agent_url + "/frames", headers=self.flow.binding_agent_headers,
            data={"metadata": json.dumps({"frame_id": frame_id, "camera_id": "door-camera", "captured_at": datetime.now(timezone.utc).isoformat(), "width": 100, "height": 100})},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertEqual(202, response.status_code, response.text)
        return frame_id

    def test_zone_and_binding_errors_do_not_lose_fall_or_clip_command(self) -> None:
        self.enable()
        for component in (self.flow.jobs.zone_frames, self.flow.jobs.monitoring):
            with self.subTest(component=type(component).__name__):
                frame_id = self._enqueue_fall_frame()
                analyzer = Mock()
                analyzer.analyze.return_value = ({"people": [], "fall": {"detected": True}}, True)
                worker = MlWorkerService(self.flow.jobs, analyzer, Mock())
                with patch.object(component, "process", side_effect=RuntimeError("zone failure")), self.assertLogs("terentiy_server.application.ml_queue", level="ERROR"):
                    self.assertTrue(worker.process_next())
                with self.uows() as uow:
                    event = uow.events.event_for_frame(frame_id)
                    self.assertIsNotNone(event)
                    command = uow.commands.command_for_event(event.id)
                    self.assertIsNotNone(command)
                    self.assertEqual("upload_clip", command.type)
                    notification = uow.monitoring.event(event.id)
                    self.assertEqual("fall", notification.kind)
                self.assertEqual(1, analyzer.analyze.call_count)
                self.assertIsNone(self.flow.jobs.claim_next())

    def test_persistence_retry_uses_saved_analysis_even_in_new_worker(self) -> None:
        frame_id = self._enqueue_fall_frame()
        analyzer = Mock()
        analysis = {"people": [], "fall": {"detected": True}}
        analyzer.analyze.return_value = (analysis, True)
        worker = MlWorkerService(self.flow.jobs, analyzer, Mock())
        with patch.object(self.flow.jobs, "_clip_command", side_effect=RuntimeError("write failed")), self.assertLogs("terentiy_server.application.worker", level="ERROR"):
            self.assertTrue(worker.process_next())
        with self.uows() as uow:
            self.assertIsNone(uow.events.event_for_frame(frame_id))
            self.assertEqual(True, uow.frames.frame(frame_id).analysis["fall_detected"])
        replacement_analyzer = Mock()
        replacement_analyzer.analyze.side_effect = AssertionError("must not analyze twice")
        replacement_worker = MlWorkerService(self.flow.jobs, replacement_analyzer, Mock())
        self.assertTrue(replacement_worker.process_next())
        replacement_analyzer.analyze.assert_not_called()
        with self.uows() as uow:
            event = uow.events.event_for_frame(frame_id)
            self.assertIsNotNone(event)
            self.assertIsNotNone(uow.commands.command_for_event(event.id))
            self.assertEqual({"processing_state": "completed"}, uow.frames.frame(frame_id).analysis)
            self.assertEqual(analysis, event.analysis)

    def _disconnect_and_reconnect(self) -> None:
        # No watchdog pass or analyzed frame between these status messages.
        for connected in (False, True):
            with patch("terentiy_server.application.agents.utc_now", return_value=self.base + timedelta(seconds=5)):
                response = self.flow.client.put(self.flow.binding_agent_url + "/status", headers=self.flow.binding_agent_headers, json={
                    "reported_at": (self.base + timedelta(seconds=5)).isoformat(),
                    "agent_online": True, "camera_connected": connected, "stream_active": connected,
                    "queue_size": 0, "software_version": "test",
                })
            self.assertEqual(200, response.status_code, response.text)

    def test_brief_disconnect_resets_dwell_and_excludes_queued_old_observations(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}])
        self.observe(0)
        self._disconnect_and_reconnect()
        self.observe(4)  # A queued frame captured before the disconnect.
        self.observe(10)
        self.assertEqual([], self.events())
        self.observe(20)
        self.assertEqual(1, len(self.events()))

    def test_brief_disconnect_does_not_rearm_an_already_reported_occupancy(self) -> None:
        self.enable()
        self.observe(0)
        original = self.events()
        self._disconnect_and_reconnect()
        self.observe(10)
        self.assertEqual(original, self.events())


class MonitoringConfigTests(unittest.TestCase):
    def test_defaults_and_invalid_values(self) -> None:
        self.assertEqual(20, MonitoringConfig().detection_loss_timeout_seconds)
        self.assertEqual(3, MonitoringConfig().zone_boundary_margin_percent)
        self.assertEqual(2, MonitoringConfig().zone_exit_confirmation_frames)
        self.assertEqual(60, MonitoringConfig().zone_alert_cooldown_seconds)
        for kwargs in (
            {"detection_loss_timeout_seconds": 0}, {"detection_loss_timeout_seconds": True},
            {"zone_boundary_margin_percent": float("nan")}, {"zone_boundary_margin_percent": 101},
            {"zone_alert_cooldown_seconds": -1}, {"zone_exit_confirmation_frames": 0},
            {"observation_timeout_seconds": float("inf")}, {"observation_timeout_seconds": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MonitoringConfig(**kwargs)


class WatchdogLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_background_watchdog_retries_after_failure_and_stops(self) -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        class Watchdog:
            calls = 0

            def tick(self) -> None:
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary database failure")
                loop.call_soon_threadsafe(stop.set)

        watchdog = Watchdog()
        with self.assertLogs("terentiy_server.app", level="ERROR"):
            await asyncio.wait_for(_watch_cameras(watchdog, stop), timeout=5)
        self.assertEqual(2, watchdog.calls)
