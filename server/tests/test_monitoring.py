from dataclasses import replace
import asyncio
from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch
from uuid import uuid4

import test_api_flow as flow
from terentiy_server.application.common import ServiceError
from terentiy_server.app import _watch_cameras
from terentiy_server.application.monitoring import DetectionLossWatchdog, ZoneMonitoringProcessor
from terentiy_server.application.notifications import MobileNotificationService
from terentiy_server.application.repositories import HouseholdRecord, MobileRecord
from terentiy_server.config.settings import MonitoringConfig
from terentiy_server.domain.monitoring import BoundaryPolicy, Observation, RuleSpec, ZoneEvaluator
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork


POLYGON = [[0.2, 0.6], [0.8, 0.6], [0.8, 0.95], [0.2, 0.95]]
POSE = {"people": [{"bbox_xyxy": [35, 20, 65, 85]}], "poses": [{"bbox_xyxy": [35, 20, 65, 85], "keypoints": [{"name": "left_ankle", "x": 45, "y": 80, "confidence": 0.9}, {"name": "right_ankle", "x": 55, "y": 80, "confidence": 0.9}]}]}


class ZoneEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
        self.evaluator = ZoneEvaluator(BoundaryPolicy(3))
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
        self.assertEqual([], self.observe(22, rules))
        self.assertEqual(["a", "b"], self.observe(32, rules))

    def test_boundary_margin_is_relative_to_zone_and_immediate_entry(self) -> None:
        rules = [RuleSpec("enter", "enter", 0), RuleSpec("exit", "exit", 0)]
        self.assertEqual(["enter"], self.observe(0, rules))
        self.assertEqual([], self.observe(1, rules, 0.805))
        self.assertEqual([], self.observe(2, rules, 0.799))
        self.assertEqual(["exit"], self.observe(3, rules, 0.82))
        self.assertEqual([], self.observe(4, rules, 0.805))
        self.assertEqual(["enter"], self.observe(5, rules))

    def test_empty_frame_is_exit_but_unknown_resets_dwell(self) -> None:
        rules = [RuleSpec("exit", "exit", 5)]
        self.assertEqual([], self.observe(0, rules, None))
        self.observe(1, rules)
        self.observe(2, rules, None)
        self.assertEqual([], self.observe(6, rules, reliable=False))
        self.assertEqual([], self.observe(7, rules, None))
        self.assertEqual(["exit"], self.observe(12, rules, None))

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
        self.observe(14)
        self.observe(24)
        self.assertEqual(2, len(self.events()))

    def test_restart_resets_timers_but_preserves_notifications(self) -> None:
        self.enable([{"trigger": "enter", "hold_seconds": 10}])
        self.observe(0)
        self.observe(9)
        self.processor = ZoneMonitoringProcessor(MonitoringConfig())
        self.observe(10)
        self.assertEqual([], self.events())
        self.observe(20)
        first = self.events()[0]["event_id"]
        self.processor = ZoneMonitoringProcessor(MonitoringConfig())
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
        for kwargs in (
            {"detection_loss_timeout_seconds": 0}, {"detection_loss_timeout_seconds": True},
            {"zone_boundary_margin_percent": float("nan")}, {"zone_boundary_margin_percent": 101},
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
