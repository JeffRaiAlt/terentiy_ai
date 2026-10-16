from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event

from terentiy_server.application.api import create_http_app
from terentiy_server.application.installations import Installation, InstallationCodeRegistry
from terentiy_server.application.agents import SqlAlchemyAgentService
from terentiy_server.application.identity import SqlAlchemyIdentityService
from terentiy_server.application.mobile import SqlAlchemyMobileService
from terentiy_server.application.ml_queue import SqlAlchemyMlQueueService
from terentiy_server.application.zones import SqlAlchemyZoneFrameService, SqlAlchemyZoneService
from terentiy_server.config.settings import ClipCommandConfig, HttpConfig, SecurityConfig, WorkerConfig, ZoneBindingConfig
from terentiy_server.persistence.database import create_session_factory
from terentiy_server.persistence.entities import Base, FallEvent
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
        self.zone_config = ZoneBindingConfig(10, 2, 60, "zone-evaluator-v1")
        self.zones = SqlAlchemyZoneService(uows, self.zone_config, http)
        self.jobs = SqlAlchemyMlQueueService(uows, storage, WorkerConfig(0.01, 3, 300), ClipCommandConfig(15, 15), "test-worker", SqlAlchemyZoneFrameService(self.zone_config))
        self.engine = engine
        self.client = TestClient(create_http_app(self.identity, self.agents, self.mobile, self.zones, lambda: True))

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
            lambda: SqlAlchemyUnitOfWork(self.sessions), self.agents.storage, WorkerConfig(0.01, 3, 300), ClipCommandConfig(15, 15), "other-worker", SqlAlchemyZoneFrameService(self.zone_config)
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
