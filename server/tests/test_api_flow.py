from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select

from terentiy_server.application.api import create_http_app
from terentiy_server.application.common import ServiceError
from terentiy_server.application.installations import Installation, InstallationCodeRegistry
from terentiy_server.application.agents import SqlAlchemyAgentService
from terentiy_server.application.identity import SqlAlchemyIdentityService
from terentiy_server.application.mobile import SqlAlchemyMobileService
from terentiy_server.application.ml_queue import SqlAlchemyMlQueueService
from terentiy_server.application.zone_view import ZoneViewTracker
from terentiy_server.application.zones import SqlAlchemyZoneFrameService, SqlAlchemyZoneService
from terentiy_server.application.monitoring import ZoneMonitoringProcessor
from terentiy_server.application.notifications import MobileNotificationService
from terentiy_server.config.settings import MonitoringConfig
from terentiy_server.config.settings import ClipCommandConfig, HttpConfig, SecurityConfig, WorkerConfig, ZoneBindingConfig
from terentiy_server.persistence.database import create_session_factory
from terentiy_server.persistence.entities import Base, FallEvent
from terentiy_server.persistence.entities.zones import Zone, ZoneBindingSession, ZoneRule
from terentiy_server.persistence.storage import FileSystemMediaStorage
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork


class ApiFlowTests(unittest.TestCase):
    """Application-flow test uses a disposable SQLAlchemy database only as a test double.

    Production configuration and Docker Compose support PostgreSQL exclusively;
    a real PostgreSQL migration smoke test is performed separately by Compose.
    """

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        engine = create_engine(f"sqlite+pysqlite:///{root / 'test.db'}")

        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection: object, _record: object) -> None:
            cursor = connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

        Base.metadata.create_all(engine)
        sessions = create_session_factory(engine)
        self.sessions = sessions
        uows = lambda: SqlAlchemyUnitOfWork(sessions)
        storage = FileSystemMediaStorage(root / "media")
        http = HttpConfig("127.0.0.1", 8080, 8, 8, 30)
        self.identity = SqlAlchemyIdentityService(
            uows,
            InstallationCodeRegistry({"INSTALL-TEST": Installation("house-1", "Test household")}),
            SecurityConfig("test-pepper"),
        )
        self.agents = SqlAlchemyAgentService(uows, storage, http)
        self.mobile = SqlAlchemyMobileService(uows, storage, http)
        self.zone_config = ZoneBindingConfig(10, 2, 60, "zone-evaluator-v1", recommended_stand_seconds=3)
        self.zones = SqlAlchemyZoneService(uows, self.zone_config, http)
        self.jobs = SqlAlchemyMlQueueService(uows, storage, WorkerConfig(0.01, 3, 300), ClipCommandConfig(15, 15), "test-worker", SqlAlchemyZoneFrameService(self.zone_config), ZoneMonitoringProcessor(MonitoringConfig(zone_alert_cooldown_seconds=0)))
        self.engine = engine
        self.client = TestClient(create_http_app(self.identity, self.agents, self.mobile, self.zones, lambda: True, MobileNotificationService(uows)))

    def tearDown(self) -> None:
        self.client.close()
        self.engine.dispose()
        self.temporary.cleanup()

    def test_agent_frame_fall_command_clip_and_mobile_visibility(self) -> None:
        activation = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST",
            "agent_name": "edge-1",
            "camera_id": "camera-1",
            "software_version": "0.2.0",
        })
        self.assertEqual(201, activation.status_code, activation.text)
        agent = activation.json()
        headers = {"Authorization": f"Bearer {agent['device_token']}"}
        agent_id = agent["agent_id"]

        status = self.client.put(f"/api/v1/agents/{agent_id}/status", headers=headers, json={
            "reported_at": "2026-09-21T10:00:00Z",
            "agent_online": True,
            "camera_connected": True,
            "stream_active": True,
            "queue_size": 0,
            "software_version": "0.2.0",
            "last_frame_at": "2026-09-21T10:00:00Z",
        })
        self.assertEqual(200, status.status_code, status.text)

        frame_id = "00000000-0000-0000-0000-000000000001"
        metadata = {
            "frame_id": frame_id,
            "camera_id": "camera-1",
            "captured_at": "2026-09-21T10:00:00Z",
            "width": 64,
            "height": 48,
            "source_video_name": "fall-sequence-001.mp4",
            "source_video_started_at_seconds": 0,
            "source_video_ended_at_seconds": 30,
            "source_video_offset_seconds": 12.5,
        }
        upload = self.client.post(
            f"/api/v1/agents/{agent_id}/frames",
            headers=headers,
            data={"metadata": json.dumps(metadata)},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertEqual(202, upload.status_code, upload.text)
        self.assertFalse(upload.json()["idempotent"])
        repeated = self.client.post(
            f"/api/v1/agents/{agent_id}/frames",
            headers=headers,
            data={"metadata": json.dumps(metadata)},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertTrue(repeated.json()["idempotent"])

        job = self.jobs.claim_next()
        self.assertIsNotNone(job)
        assert job is not None
        self.assertEqual("fall-sequence-001.mp4", job.source_video_name)
        self.assertEqual(0.0, job.source_video_started_at_seconds)
        self.assertEqual(30.0, job.source_video_ended_at_seconds)
        self.assertEqual(12.5, job.source_video_offset_seconds)
        completed = self.jobs.complete(
            job,
            {"fall": {"detected": True}},
            fall_detected=True,
        )
        event_id, command_id = completed["event_id"], completed["command_id"]
        self.assertIsNotNone(event_id)
        self.assertIsNotNone(command_id)

        commands = self.client.get(f"/api/v1/agents/{agent_id}/commands", headers=headers)
        self.assertEqual(200, commands.status_code, commands.text)
        command = commands.json()["items"][0]
        self.assertEqual(command_id, command["id"])
        self.assertEqual("upload_clip", command["type"])
        self.assertEqual("fall-sequence-001.mp4", command["payload"]["source_video_name"])
        self.assertEqual(12.5, command["payload"]["source_video_offset_seconds"])

        mobile = self.client.post("/api/v1/mobile/activate", json={
            "installation_code": "INSTALL-TEST", "device_id": "phone-1", "pin": "123456",
        })
        self.assertEqual(201, mobile.status_code, mobile.text)
        mobile_headers = {"Authorization": f"Bearer {mobile.json()['access_token']}"}
        self.assertEqual([], self.client.get("/api/v1/events", headers=mobile_headers).json()["items"])

        clip_metadata = {
            "command_id": command_id,
            "event_id": event_id,
            "captured_at": "2026-09-21T10:00:00Z",
            "started_at": "2026-09-21T09:59:45Z",
            "ended_at": "2026-09-21T10:00:15Z",
        }
        clip = self.client.post(
            f"/api/v1/agents/{agent_id}/clips",
            headers=headers,
            data={"metadata": json.dumps(clip_metadata)},
            files={"clip": ("clip.mp4", b"0000ftypisomtest", "video/mp4")},
        )
        self.assertEqual(202, clip.status_code, clip.text)
        media_id = clip.json()["media_id"]
        acknowledgement = self.client.post(
            f"/api/v1/agents/{agent_id}/commands/{command_id}/ack",
            headers=headers,
            json={"status": "completed", "result": {"media_id": media_id}},
        )
        self.assertEqual(200, acknowledgement.status_code, acknowledgement.text)

        self.assertEqual(1, len(self.client.get("/api/v1/agents", headers=mobile_headers).json()["items"]))
        events = self.client.get("/api/v1/events", headers=mobile_headers)
        self.assertEqual(event_id, events.json()["items"][0]["id"])
        self.assertEqual(metadata["frame_id"], events.json()["items"][0]["frame_id"])
        self.assertIsNotNone(events.json()["items"][0]["frame_media_id"])
        self.assertEqual(media_id, events.json()["items"][0]["clip_media_id"])
        media = self.client.get(f"/api/v1/media/{media_id}", headers=mobile_headers)
        self.assertEqual(b"0000ftypisomtest", media.content)

    def test_agent_token_cannot_access_another_agent(self) -> None:
        first = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "one", "camera_id": "one", "software_version": "1",
        }).json()
        second = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "two", "camera_id": "two", "software_version": "1",
        }).json()
        response = self.client.get(
            f"/api/v1/agents/{second['agent_id']}/commands",
            headers={"Authorization": f"Bearer {first['device_token']}"},
        )
        self.assertEqual(403, response.status_code)

    def test_agent_lease_keeps_one_agent_stream_on_one_worker(self) -> None:
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "one", "camera_id": "one", "software_version": "1",
        }).json()
        headers = {"Authorization": f"Bearer {agent['device_token']}"}
        for number, captured_at in enumerate(("2026-09-21T10:00:00Z", "2026-09-21T10:00:01Z"), start=1):
            response = self.client.post(
                f"/api/v1/agents/{agent['agent_id']}/frames",
                headers=headers,
                data={"metadata": json.dumps({
                    "frame_id": f"00000000-0000-0000-0000-0000000001{number:02d}",
                    "camera_id": "one", "captured_at": captured_at, "width": 64, "height": 48,
                })},
                files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
            )
            self.assertEqual(202, response.status_code, response.text)

        other_worker = SqlAlchemyMlQueueService(
            lambda: SqlAlchemyUnitOfWork(self.sessions), self.agents.storage, WorkerConfig(0.01, 3, 300), ClipCommandConfig(15, 15), "other-worker", SqlAlchemyZoneFrameService(self.zone_config), ZoneMonitoringProcessor(MonitoringConfig(zone_alert_cooldown_seconds=0))
        )
        first = self.jobs.claim_next()
        self.assertIsNotNone(first)
        self.assertIsNone(other_worker.claim_next())
        assert first is not None
        self.jobs.complete(first, {"fall": {"detected": False}}, fall_detected=False)
        second = self.jobs.claim_next()
        self.assertIsNotNone(second)
        assert second is not None
        self.assertGreater(second.captured_at, first.captured_at)
        self.jobs.abandon(second)
        recovered = other_worker.claim_next()
        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertEqual(second.job_id, recovered.job_id)

    def test_reprocessing_frame_with_existing_event_is_idempotent(self) -> None:
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "one", "camera_id": "one", "software_version": "1",
        }).json()
        frame_id = "00000000-0000-0000-0000-000000000201"
        captured_at = "2026-09-21T10:00:00Z"
        response = self.client.post(
            f"/api/v1/agents/{agent['agent_id']}/frames",
            headers={"Authorization": f"Bearer {agent['device_token']}"},
            data={"metadata": json.dumps({"frame_id": frame_id, "camera_id": "one", "captured_at": captured_at, "width": 64, "height": 48})},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertEqual(202, response.status_code, response.text)
        event_id = "00000000-0000-0000-0000-000000000202"
        with self.sessions.begin() as session:
            session.add(FallEvent(
                id=event_id, agent_id=agent["agent_id"], frame_id=frame_id,
                captured_at=datetime.fromisoformat(captured_at.replace("Z", "+00:00")), status="confirmed",
                analysis_json={"fall": {"detected": True}}, clip_media_id=None,
                created_at=datetime.now(timezone.utc),
            ))
        item = self.jobs.claim_next()
        self.assertIsNotNone(item)
        assert item is not None
        completed = self.jobs.complete(item, {"fall": {"detected": True}}, fall_detected=True)
        self.assertEqual(event_id, completed["event_id"])
        self.assertIsNone(completed["command_id"])

    def test_mobile_zone_is_bound_only_after_server_pose_observations(self) -> None:
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "door", "camera_id": "door-camera", "software_version": "1",
        }).json()
        agent_headers = {"Authorization": f"Bearer {agent['device_token']}"}
        mobile = self.client.post("/api/v1/mobile/activate", json={
            "installation_code": "INSTALL-TEST", "device_id": "zone-phone", "pin": "123456",
        }).json()
        mobile_headers = {"Authorization": f"Bearer {mobile['access_token']}"}
        base_time = datetime.now(timezone.utc)

        def upload_and_analyze(number: int, captured_at: datetime, analysis: dict[str, object]) -> str:
            frame_id = f"00000000-0000-0000-0000-0000000003{number:02d}"
            response = self.client.post(
                f"/api/v1/agents/{agent['agent_id']}/frames", headers=agent_headers,
                data={"metadata": json.dumps({"frame_id": frame_id, "camera_id": "door-camera", "captured_at": captured_at.isoformat().replace("+00:00", "Z"), "width": 100, "height": 100})},
                files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
            )
            self.assertEqual(202, response.status_code, response.text)
            item = self.jobs.claim_next(); self.assertIsNotNone(item)
            assert item is not None
            self.jobs.complete(item, analysis, fall_detected=False)
            return frame_id

        reference_frame_id = upload_and_analyze(1, base_time, {"people": []})
        current = self.client.get(f"/api/v1/agents/{agent['agent_id']}/cameras/door-camera/current-frame", headers=mobile_headers)
        self.assertEqual(reference_frame_id, current.json()["frame_id"])
        created = self.client.post(
            f"/api/v1/agents/{agent['agent_id']}/cameras/door-camera/zones", headers=mobile_headers,
            json={"name": "Перед дверью", "polygon": [[0.2, 0.6], [0.8, 0.6], [0.8, 0.95], [0.2, 0.95]], "reference_frame_id": reference_frame_id},
        )
        self.assertEqual(201, created.status_code, created.text)
        zone = created.json(); self.assertEqual("draft", zone["state"])
        started = self.client.post(
            f"/api/v1/agents/{agent['agent_id']}/cameras/door-camera/zones/{zone['zone_id']}/binding-sessions", headers=mobile_headers,
            json={"zone_version": zone["version"]},
        )
        self.assertEqual(201, started.status_code, started.text)
        session_id = started.json()["binding_session_id"]
        pose = {"people": [{"bbox_xyxy": [35, 20, 65, 85]}], "poses": [{"track_id": 1, "bbox_xyxy": [35, 20, 65, 85], "keypoints": [{"name": "left_ankle", "x": 45, "y": 80, "confidence": 0.9}, {"name": "right_ankle", "x": 55, "y": 80, "confidence": 0.9}]}]}
        upload_and_analyze(2, base_time + timedelta(seconds=1), pose)
        upload_and_analyze(3, base_time + timedelta(seconds=2), pose)
        result = self.client.get(f"/api/v1/agents/{agent['agent_id']}/cameras/door-camera/zones/{zone['zone_id']}/binding-sessions/{session_id}", headers=mobile_headers)
        self.assertEqual(200, result.status_code, result.text)
        self.assertEqual("bound", result.json()["state"])
        self.assertEqual(2, result.json()["progress"]["accepted_observations"])
        self.assertEqual("full", result.json()["progress"]["last_observation"]["quality"])

    def test_zone_rules_switch_and_patch_keep_binding(self) -> None:
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "door", "camera_id": "door-camera", "software_version": "1",
        }).json()
        agent_headers = {"Authorization": f"Bearer {agent['device_token']}"}
        mobile = self.client.post("/api/v1/mobile/activate", json={
            "installation_code": "INSTALL-TEST", "device_id": "rules-phone", "pin": "123456",
        }).json()
        headers = {"Authorization": f"Bearer {mobile['access_token']}"}
        base_time = datetime.now(timezone.utc)

        def upload_and_analyze(number: int, captured_at: datetime, analysis: dict[str, object]) -> str:
            frame_id = f"00000000-0000-0000-0000-0000000004{number:02d}"
            response = self.client.post(
                f"/api/v1/agents/{agent['agent_id']}/frames", headers=agent_headers,
                data={"metadata": json.dumps({"frame_id": frame_id, "camera_id": "door-camera", "captured_at": captured_at.isoformat().replace("+00:00", "Z"), "width": 100, "height": 100})},
                files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
            )
            self.assertEqual(202, response.status_code, response.text)
            item = self.jobs.claim_next(); self.assertIsNotNone(item)
            assert item is not None
            self.jobs.complete(item, analysis, fall_detected=False)
            return frame_id

        zones_url = f"/api/v1/agents/{agent['agent_id']}/cameras/door-camera/zones"
        polygon = [[0.2, 0.6], [0.8, 0.6], [0.8, 0.95], [0.2, 0.95]]
        reference = upload_and_analyze(1, base_time, {"people": []})

        # Новая зона выключена; настройки передаются при включении.
        plain = self.client.post(zones_url, headers=headers, json={"name": "Окно", "polygon": polygon, "reference_frame_id": reference})
        self.assertEqual(201, plain.status_code, plain.text)
        self.assertFalse(plain.json()["enabled"])
        self.assertEqual(1, plain.json()["revision"])
        self.assertEqual([], plain.json()["rules"])

        night = {"trigger": "exit", "schedule": {"from": "22:00", "to": "07:00", "time_zone": "Europe/Moscow"}}
        created = self.client.post(zones_url, headers=headers, json={
            "name": "Дверь", "polygon": polygon, "reference_frame_id": reference, "rules": [night],
        })
        self.assertEqual(201, created.status_code, created.text)
        zone = created.json()
        self.assertEqual("exit", zone["rules"][0]["trigger"])
        self.assertEqual(night["schedule"], zone["rules"][0]["schedule"])
        zone_url = f"{zones_url}/{zone['zone_id']}"

        for bad in (
            [{"trigger": "stay"}],
            [{"trigger": "enter", "schedule": {"from": "09:00", "to": "09:00", "time_zone": "Europe/Moscow"}}],
            [{"trigger": "enter", "schedule": {"from": "9:00", "to": "10:00", "time_zone": "Europe/Moscow"}}],
            [{"trigger": "enter", "schedule": {"from": "09:00", "to": "10:00", "time_zone": "Mars/Base"}}],
            [{"trigger": "enter"}] * 6,
        ):
            response = self.client.post(zones_url, headers=headers, json={"name": "X", "polygon": polygon, "reference_frame_id": reference, "rules": bad})
            self.assertEqual(422, response.status_code, bad)
            self.assertEqual("invalid_zone", response.json()["code"], bad)

        started = self.client.post(f"{zone_url}/binding-sessions", headers=headers, json={"zone_version": 1})
        self.assertEqual(201, started.status_code, started.text)
        pose = {"people": [{"bbox_xyxy": [35, 20, 65, 85]}], "poses": [{"track_id": 1, "bbox_xyxy": [35, 20, 65, 85], "keypoints": [{"name": "left_ankle", "x": 45, "y": 80, "confidence": 0.9}, {"name": "right_ankle", "x": 55, "y": 80, "confidence": 0.9}]}]}
        upload_and_analyze(2, base_time + timedelta(seconds=1), pose)
        upload_and_analyze(3, base_time + timedelta(seconds=2), pose)
        self.assertEqual("bound", self.client.get(zone_url, headers=headers).json()["state"])

        # Имя не трогает привязку и версию разметки.
        switched = self.client.patch(zone_url, headers=headers, json={"revision": 1, "name": "Входная дверь"})
        self.assertEqual(200, switched.status_code, switched.text)
        self.assertEqual(("bound", 1, 2, False, "Входная дверь"), (switched.json()["state"], switched.json()["version"], switched.json()["revision"], switched.json()["enabled"], switched.json()["name"]))

        stale = self.client.patch(zone_url, headers=headers, json={"revision": 1, "name": "Stale"})
        self.assertEqual(409, stale.status_code)
        self.assertEqual("zone_revision_conflict", stale.json()["code"])

        # Правила заменяются целиком; rule_id сохраняет идентичность прежнего правила.
        rule_id = zone["rules"][0]["rule_id"]
        ruled = self.client.patch(zone_url, headers=headers, json={"revision": 2, "rules": [{"rule_id": rule_id, "trigger": "enter"}, night]})
        self.assertEqual(200, ruled.status_code, ruled.text)
        self.assertEqual(rule_id, ruled.json()["rules"][0]["rule_id"])
        self.assertNotIn("schedule", ruled.json()["rules"][0])
        self.assertEqual("exit", ruled.json()["rules"][1]["trigger"])
        self.assertEqual("bound", ruled.json()["state"])

        half = self.client.patch(zone_url, headers=headers, json={"revision": 3, "polygon": polygon})
        self.assertEqual(422, half.status_code)

        # Перерисовка через PATCH требует текущего кадра и сбрасывает привязку.
        fresh = upload_and_analyze(4, base_time + timedelta(seconds=3), {"people": []})
        redrawn = self.client.patch(zone_url, headers=headers, json={"revision": 3, "polygon": [[0.1, 0.5], [0.9, 0.5], [0.9, 0.95]], "reference_frame_id": fresh})
        self.assertEqual(200, redrawn.status_code, redrawn.text)
        self.assertEqual(("draft", 2, 4, False), (redrawn.json()["state"], redrawn.json()["version"], redrawn.json()["revision"], redrawn.json()["enabled"]))
        self.assertEqual(2, len(redrawn.json()["rules"]))

        self.assertEqual(204, self.client.delete(zone_url, headers=headers).status_code)
        with self.sessions() as session:
            self.assertEqual([], list(session.scalars(select(ZoneRule).where(ZoneRule.zone_id == zone["zone_id"]))))

    def test_zone_rule_id_invalid_types_return_422(self) -> None:
        self._start_test_binding()
        for rule_id in ([], {}, 1, True, None, "unknown-rule"):
            with self.subTest(rule_id=rule_id):
                response = self.client.patch(self.binding_zone_url, headers=self.binding_headers, json={
                    "revision": 1, "rules": [{"trigger": "enter", "rule_id": rule_id}],
                })
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual("invalid_zone", response.json()["code"])
        current = self.client.get(self.binding_zone_url, headers=self.binding_headers).json()
        self.assertEqual(1, current["revision"])
        self.assertEqual(self.binding_zone["rules"], current["rules"])

    def test_monitoring_requires_explicit_enable_with_settings(self) -> None:
        self._start_test_binding()
        url, headers = self.binding_zone_url, self.binding_headers
        self.assertFalse(self.binding_zone["enabled"])
        self.assertIsNone(self.binding_zone["enabled_at"])
        self.assertEqual(409, self.client.post(f"{url}/monitoring/enable", headers=headers, json={"revision": 1}).status_code)
        self.assertEqual(422, self.client.patch(url, headers=headers, json={"revision": 1, "enabled": True}).status_code)
        pose = {"people": [{"bbox_xyxy": [35, 20, 65, 85]}], "poses": [{"track_id": 1, "bbox_xyxy": [35, 20, 65, 85], "keypoints": [{"name": "left_ankle", "x": 45, "y": 80, "confidence": 0.9}, {"name": "right_ankle", "x": 55, "y": 80, "confidence": 0.9}]}]}
        self._analyze_binding_frame(pose)
        self._analyze_binding_frame(pose)
        for hold in (-1, True, 0.5, "5", None, 2147483648):
            response = self.client.post(f"{url}/monitoring/enable", headers=headers, json={
                "revision": 1, "rules": [{"trigger": "enter", "hold_seconds": hold}],
            })
            self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(422, self.client.post(f"{url}/monitoring/enable", headers=headers, json={"revision": 1, "rules": []}).status_code)
        rule = {"trigger": "enter", "hold_seconds": 10, "schedule": {"from": "22:00", "to": "07:00", "time_zone": "Europe/Moscow"}}
        enabled = self.client.post(f"{url}/monitoring/enable", headers=headers, json={"revision": 1, "rules": [rule]})
        self.assertEqual(200, enabled.status_code, enabled.text)
        zone = enabled.json()
        self.assertTrue(zone["enabled"])
        self.assertIsNotNone(zone["enabled_at"])
        self.assertEqual(("bound", 1, 2), (zone["state"], zone["version"], zone["revision"]))
        self.assertEqual(10, zone["rules"][0]["hold_seconds"])
        self.assertEqual(rule["schedule"], zone["rules"][0]["schedule"])
        self.assertEqual(zone, self.client.get(url, headers=headers).json())
        self.assertEqual(409, self.client.post(f"{url}/monitoring/enable", headers=headers, json={"revision": 2}).status_code)
        self.assertEqual(409, self.client.patch(url, headers=headers, json={"revision": 2, "rules": []}).status_code)
        self.assertEqual(409, self.client.post(f"{url}/monitoring/disable", headers=headers, json={"revision": 1}).status_code)
        disabled = self.client.post(f"{url}/monitoring/disable", headers=headers, json={"revision": 2})
        self.assertEqual(200, disabled.status_code, disabled.text)
        self.assertFalse(disabled.json()["enabled"])
        self.assertIsNone(disabled.json()["enabled_at"])
        self.assertEqual(zone["rules"], disabled.json()["rules"])
        # Повторное отключение не меняет revision.
        self.assertEqual(3, self.client.post(f"{url}/monitoring/disable", headers=headers, json={"revision": 3}).json()["revision"])
        enabled = self.client.post(f"{url}/monitoring/enable", headers=headers, json={"revision": 3})
        self.assertEqual(200, enabled.status_code, enabled.text)
        self.assertEqual("enter", enabled.json()["rules"][0]["trigger"])
        self.assertEqual(0, enabled.json()["rules"][0]["hold_seconds"])
        self.assertNotIn("schedule", enabled.json()["rules"][0])
        self.assertNotEqual(zone["enabled_at"], enabled.json()["enabled_at"])
        redrawn = self.client.put(url, headers=headers, json={
            "name": "Redrawn", "polygon": self.binding_zone["polygon"],
            "reference_frame_id": self.binding_reference_frame, "version": 1,
        })
        self.assertEqual(200, redrawn.status_code, redrawn.text)
        self.assertFalse(redrawn.json()["enabled"])
        self.assertIsNone(redrawn.json()["enabled_at"])

    def test_stale_zone_write_cannot_restore_enabled_or_replace_rules(self) -> None:
        self._start_test_binding()
        zone_id = self.binding_zone["zone_id"]
        with self.assertRaises(ServiceError) as conflict:
            with SqlAlchemyUnitOfWork(self.sessions) as stale:
                original = stale.zones.zone(zone_id)
                assert original is not None
                switched = self.client.patch(self.binding_zone_url, headers=self.binding_headers, json={
                    "revision": 1, "name": "Fresh phone",
                })
                self.assertEqual(200, switched.status_code, switched.text)
                stale.zones.replace_zone_rules(zone_id, [])
                stale.zones.save_zone(replace(original, enabled=True, name="Stale phone", revision=2))
        self.assertEqual((409, "zone_revision_conflict"), (conflict.exception.status, conflict.exception.code))
        current = self.client.get(self.binding_zone_url, headers=self.binding_headers).json()
        self.assertFalse(current["enabled"])
        self.assertEqual("Fresh phone", current["name"])
        self.assertEqual(2, current["revision"])
        self.assertEqual(self.binding_zone["rules"], current["rules"])

    def test_stale_zone_write_cannot_overwrite_binding_state(self) -> None:
        self._start_test_binding()
        zone_id = self.binding_zone["zone_id"]
        with self.assertRaises(ServiceError):
            with SqlAlchemyUnitOfWork(self.sessions) as stale:
                original = stale.zones.zone(zone_id)
                assert original is not None
                with SqlAlchemyUnitOfWork(self.sessions) as worker:
                    current = worker.zones.zone(zone_id)
                    assert current is not None
                    worker.zones.save_zone(replace(current, state="bound"))
                stale.zones.save_zone(replace(original, enabled=False, revision=2))
        current = self.client.get(self.binding_zone_url, headers=self.binding_headers).json()
        self.assertEqual("bound", current["state"])
        self.assertFalse(current["enabled"])

    def _start_test_binding(self) -> None:
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "door", "camera_id": "door-camera", "software_version": "1",
        }).json()
        self.binding_agent_url = f"/api/v1/agents/{agent['agent_id']}"
        self.binding_agent_headers = {"Authorization": f"Bearer {agent['device_token']}"}
        mobile = self.client.post("/api/v1/mobile/activate", json={
            "installation_code": "INSTALL-TEST", "device_id": "zone-phone", "pin": "123456",
        }).json()
        self.binding_headers = {"Authorization": f"Bearer {mobile['access_token']}"}
        self.binding_reference_frame = self._analyze_binding_frame({"people": []})
        self.binding_zones_url = f"{self.binding_agent_url}/cameras/door-camera/zones"
        created = self.client.post(self.binding_zones_url, headers=self.binding_headers, json={
            "name": "Door", "polygon": [[0.2, 0.6], [0.8, 0.6], [0.8, 0.95], [0.2, 0.95]],
            "reference_frame_id": self.binding_reference_frame,
        })
        self.assertEqual(201, created.status_code, created.text)
        self.binding_zone = created.json()
        self.binding_zone_url = f"{self.binding_zones_url}/{self.binding_zone['zone_id']}"
        started = self.client.post(f"{self.binding_zone_url}/binding-sessions", headers=self.binding_headers, json={"zone_version": 1})
        self.assertEqual(201, started.status_code, started.text)
        self.binding_session = started.json()
        self.assertEqual(3, self.binding_session["recommended_stand_seconds"])
        self.binding_started_at = datetime.fromisoformat(self.binding_session["started_at"].replace("Z", "+00:00"))

    def _analyze_binding_frame(self, analysis: dict[str, object]) -> str:
        frame_id = str(uuid4())
        uploaded = self.client.post(
            f"{self.binding_agent_url}/frames", headers=self.binding_agent_headers,
            data={"metadata": json.dumps({"frame_id": frame_id, "camera_id": "door-camera", "captured_at": datetime.now(timezone.utc).isoformat(), "width": 100, "height": 100})},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertEqual(202, uploaded.status_code, uploaded.text)
        job = self.jobs.claim_next()
        self.assertIsNotNone(job)
        assert job is not None
        self.jobs.complete(job, analysis, fall_detected=False)
        return frame_id

    def _assert_binding_expired(self, failure_code: str) -> None:
        # Inspect persisted state without polling the binding-session endpoint.
        with self.sessions() as session:
            zone = session.get(Zone, self.binding_zone["zone_id"])
            binding = session.get(ZoneBindingSession, self.binding_session["binding_session_id"])
            assert zone is not None and binding is not None
            self.assertEqual("draft", zone.state)
            self.assertEqual(1, zone.version)
            self.assertEqual("expired", binding.state)
            self.assertEqual(failure_code, binding.failure_code)
            self.assertIsNotNone(binding.finished_at)

    def test_get_zone_expires_binding_after_65_seconds_without_session_poll(self) -> None:
        self._start_test_binding()
        self._analyze_binding_frame({"people": []})
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            response = self.client.get(self.binding_zone_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("draft", response.json()["state"])
        self._assert_binding_expired("no_person_detected")

    def test_list_zones_expires_binding_without_session_poll(self) -> None:
        self._start_test_binding()
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            response = self.client.get(self.binding_zones_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("draft", response.json()["items"][0]["state"])
        self._assert_binding_expired("camera_unavailable")

    def test_get_zone_expires_binding_when_no_frames_arrive(self) -> None:
        self._start_test_binding()
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            response = self.client.get(self.binding_zone_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("draft", response.json()["state"])
        self._assert_binding_expired("camera_unavailable")

    def test_binding_does_not_report_view_change_for_a_stale_frame(self) -> None:
        self._start_test_binding()
        config = MonitoringConfig()
        tracker = ZoneViewTracker(self.agents.storage, config)
        self.jobs.monitoring = ZoneMonitoringProcessor(config, tracker)
        delayed = datetime.now(timezone.utc) + timedelta(seconds=config.observation_timeout_seconds + 5)
        with patch("terentiy_server.application.monitoring.utc_now", return_value=delayed):
            self._analyze_binding_frame({})

        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            response = self.client.get(self.binding_zone_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self._assert_binding_expired("camera_unavailable")

    def test_binding_reports_view_change_when_a_fresh_frame_cannot_be_aligned(self) -> None:
        self._start_test_binding()
        config = MonitoringConfig()
        tracker = ZoneViewTracker(self.agents.storage, config)
        self.jobs.monitoring = ZoneMonitoringProcessor(config, tracker)
        with patch.object(tracker, "_features", return_value=None):
            self._analyze_binding_frame({})

        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            response = self.client.get(self.binding_zone_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self._assert_binding_expired("camera_view_changed")

    def test_worker_expires_binding_and_restores_zone_without_mobile_requests(self) -> None:
        self._start_test_binding()
        self._analyze_binding_frame({"people": []})
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            self._analyze_binding_frame({"people": []})
        self._assert_binding_expired("no_person_detected")

    def test_get_binding_expires_session_and_restores_zone(self) -> None:
        self._start_test_binding()
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=60)):
            response = self.client.get(
                f"{self.binding_zone_url}/binding-sessions/{self.binding_session['binding_session_id']}", headers=self.binding_headers,
            )
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("expired", response.json()["state"])
        self._assert_binding_expired("camera_unavailable")

    def test_zone_binding_remains_active_before_deadline(self) -> None:
        self._start_test_binding()
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=59)):
            response = self.client.get(self.binding_zone_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("binding", response.json()["state"])
        with self.sessions() as session:
            binding = session.get(ZoneBindingSession, self.binding_session["binding_session_id"])
            assert binding is not None
            self.assertEqual("waiting_for_frame", binding.state)
            self.assertIsNone(binding.finished_at)

    def test_restart_binding_and_poll_old_session_preserves_new_attempt(self) -> None:
        self._start_test_binding()
        with patch("terentiy_server.application.zones.utc_now", return_value=self.binding_started_at + timedelta(seconds=65)):
            restarted = self.client.post(f"{self.binding_zone_url}/binding-sessions", headers=self.binding_headers, json={"zone_version": 1})
            self.assertEqual(201, restarted.status_code, restarted.text)
            new_id = restarted.json()["binding_session_id"]
            self.assertNotEqual(self.binding_session["binding_session_id"], new_id)
            old = self.client.get(f"{self.binding_zone_url}/binding-sessions/{self.binding_session['binding_session_id']}", headers=self.binding_headers)
            self.assertEqual(200, old.status_code, old.text)
            self.assertEqual("expired", old.json()["state"])
            zone = self.client.get(self.binding_zone_url, headers=self.binding_headers)
            self.assertEqual("binding", zone.json()["state"])
            duplicate = self.client.post(f"{self.binding_zone_url}/binding-sessions", headers=self.binding_headers, json={"zone_version": 1})
            self.assertEqual(409, duplicate.status_code, duplicate.text)
        with self.sessions() as session:
            binding = session.get(ZoneBindingSession, new_id)
            assert binding is not None
            self.assertEqual("waiting_for_frame", binding.state)
            self.assertIsNone(binding.finished_at)

    def test_get_zone_repairs_previously_expired_binding(self) -> None:
        self._start_test_binding()
        with self.sessions.begin() as session:
            binding = session.get(ZoneBindingSession, self.binding_session["binding_session_id"])
            assert binding is not None
            binding.state = "expired"
            binding.failure_code = "camera_unavailable"
            binding.finished_at = self.binding_started_at + timedelta(seconds=65)
        response = self.client.get(self.binding_zone_url, headers=self.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("draft", response.json()["state"])
        self._assert_binding_expired("camera_unavailable")

    def test_update_zone_is_not_blocked_by_expired_binding(self) -> None:
        self._start_test_binding()
        with self.sessions.begin() as session:
            binding = session.get(ZoneBindingSession, self.binding_session["binding_session_id"])
            assert binding is not None
            binding.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        response = self.client.put(self.binding_zone_url, headers=self.binding_headers, json={
            "name": "Updated door", "polygon": self.binding_zone["polygon"],
            "reference_frame_id": self.binding_reference_frame, "version": 1,
        })
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("draft", response.json()["state"])
        self.assertEqual(2, response.json()["version"])
