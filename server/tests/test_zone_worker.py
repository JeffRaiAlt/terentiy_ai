"""Worker и критические зоны без API зон: условия берутся из таблиц, результат пишется в таблицы.

Зоны здесь создаются прямо в БД — так их может заполнять и аналитика, и любой
будущий API. Проверяется только связка очереди ML-задач с таблицами зон.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event

from terentiy_server.application.api import create_http_app
from terentiy_server.application.installations import Installation, InstallationCodeRegistry
from terentiy_server.application.services import AgentService, IdentityService, MobileReadService, PostgresMlJobQueue
from terentiy_server.config.settings import ClipCommandConfig, HttpConfig, SecurityConfig, WorkerConfig, ZoneStorageConfig
from terentiy_server.domain.types import ZoneTriggerType
from terentiy_server.persistence.database import create_session_factory
from terentiy_server.persistence.models import Base, CapturedFrame, Zone, ZoneEvent, ZoneRule, ZoneSettings
from terentiy_server.persistence.storage import FileSystemMediaStorage


SQUARE = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]


class ZoneWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.engine = create_engine(f"sqlite+pysqlite:///{root / 'test.db'}")

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection: object, _record: object) -> None:
            cursor = connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

        Base.metadata.create_all(self.engine)
        self.sessions = create_session_factory(self.engine)
        storage = FileSystemMediaStorage(root / "media")
        http = HttpConfig("127.0.0.1", 8080, 8, 8, 30)
        identity = IdentityService(
            self.sessions,
            InstallationCodeRegistry({"INSTALL-TEST": Installation("house-1", "Test household")}),
            SecurityConfig("test-pepper"),
        )
        self.jobs = PostgresMlJobQueue(
            self.sessions, storage, WorkerConfig(0.01, 3, 300), ClipCommandConfig(15, 15), "test-worker",
            ZoneStorageConfig(default_timezone="Europe/Moscow", event_retention_days=30),
        )
        self.client = TestClient(create_http_app(
            identity, AgentService(self.sessions, storage, http), MobileReadService(self.sessions, storage, http), lambda: True,
        ))
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "edge-1", "camera_id": "camera-1", "software_version": "1",
        }).json()
        self.agent_id = agent["agent_id"]
        self.agent_headers = {"Authorization": f"Bearer {agent['device_token']}"}
        self.frame_number = 0

    def tearDown(self) -> None:
        self.client.close()
        self.engine.dispose()
        self.temporary.cleanup()

    def _frame(self, captured_at: datetime) -> str:
        self.frame_number += 1
        frame_id = f"00000000-0000-0000-0000-{self.frame_number:012d}"
        response = self.client.post(
            f"/api/v1/agents/{self.agent_id}/frames",
            headers=self.agent_headers,
            data={"metadata": json.dumps({
                "frame_id": frame_id, "camera_id": "camera-1",
                "captured_at": captured_at.isoformat().replace("+00:00", "Z"), "width": 640, "height": 480,
            })},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")},
        )
        self.assertEqual(202, response.status_code, response.text)
        return frame_id

    def _zone(self, *rules: tuple[str, int | None, dict | None]) -> tuple[str, list[str]]:
        """Создать зону с условиями прямо в таблицах."""
        now = datetime.now(timezone.utc)
        zone_id = str(uuid4())
        rule_ids = [str(uuid4()) for _ in rules]
        with self.sessions.begin() as session:
            session.add(Zone(
                id=zone_id, agent_id=self.agent_id, camera_id="camera-1", name="Кухня", template="custom",
                polygon_json=SQUARE, reference_media_id=None, last_visit_at=None, version=1,
                created_at=now, updated_at=now, deleted_at=None,
            ))
            session.flush()
            for rule_id, (trigger, seconds, schedule) in zip(rule_ids, rules):
                session.add(ZoneRule(
                    id=rule_id, zone_id=zone_id, trigger_type=trigger, trigger_seconds=seconds, schedule_json=schedule,
                    state_json=None, version=1, created_at=now, updated_at=now, deleted_at=None,
                ))
        return zone_id, rule_ids

    def _claim(self):
        job = self.jobs.claim_next()
        assert job is not None
        return job

    def test_worker_receives_rules_with_home_timezone(self) -> None:
        _zone_id, (instant, window) = self._zone(("instant", None, None), ("missed_window", None, {"from": "08:00", "to": "10:00"}))
        self._frame(datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc))
        job = self._claim()
        self.assertEqual([instant, window], [item.rule_id for item in job.zones])
        self.assertIs(ZoneTriggerType.INSTANT, job.zones[0].trigger_type)
        # Пока часовой пояс дома не задан — пояс из конфигурации сервера.
        self.assertEqual("Europe/Moscow", job.zones[1].schedule.timezone)
        with self.sessions.begin() as session:
            session.add(ZoneSettings(agent_id=self.agent_id, timezone="Asia/Yekaterinburg", zones_version=1, updated_at=datetime.now(timezone.utc)))
        self.jobs.complete(job, {"zones": []}, fall_detected=False)
        self._frame(datetime(2026, 10, 10, 12, 0, 1, tzinfo=timezone.utc))
        self.assertEqual("Asia/Yekaterinburg", self._claim().zones[1].schedule.timezone)

    def test_broken_rule_is_skipped(self) -> None:
        _zone_id, (broken, good) = self._zone(("instant", None, {"from": "nonsense"}), ("dwell", 60, None))
        self._frame(datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc))
        with self.assertLogs("terentiy_server.application.services", level="WARNING"):
            job = self._claim()
        self.assertEqual([good], [item.rule_id for item in job.zones])

    def test_complete_records_event_state_and_visit(self) -> None:
        zone_id, (rule_id,) = self._zone(("instant", None, None))
        frame_id = self._frame(datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc))
        job = self._claim()
        result = {
            "zone_id": zone_id, "rule_id": rule_id, "rule_version": 1, "state": "occupied", "points": [],
            "rule_state": {"phase": "occupied"}, "visit_at": "2026-10-10T11:59:30Z",
            "event": {"event_type": "zone_entered", "occupied_since": "2026-10-10T11:59:59Z", "left_at": None, "track_ids": [3], "zone": job.zones[0].snapshot()},
        }
        self.jobs.complete(job, {"zones": [result]}, fall_detected=False)
        # Повторная обработка того же кадра события не дублирует.
        with self.sessions.begin() as session:
            frame = session.get(CapturedFrame, frame_id)
            self.assertEqual([], self.jobs._record_zone_events(session, frame, {"zones": [result]}))
        with self.sessions() as session:
            events = list(session.query(ZoneEvent))
            self.assertEqual(["zone_entered"], [item.event_type for item in events])
            self.assertEqual("Кухня", events[0].zone_snapshot_json["name"])
            self.assertEqual({"phase": "occupied"}, session.get(ZoneRule, rule_id).state_json)
            self.assertEqual(datetime(2026, 10, 10, 11, 59, 30), session.get(Zone, zone_id).last_visit_at.replace(tzinfo=None))
            # Снимок состояния пишется в условие, но не в кадр.
            self.assertNotIn("rule_state", session.get(CapturedFrame, frame_id).analysis_json["zones"][0])

    def test_state_of_changed_or_deleted_rule_is_not_written(self) -> None:
        zone_id, (rule_id,) = self._zone(("dwell", 60, None))
        self._frame(datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc))
        job = self._claim()
        with self.sessions.begin() as session:
            rule = session.get(ZoneRule, rule_id)
            rule.trigger_seconds, rule.version = 120, 2
        self.jobs.complete(job, {"zones": [{"zone_id": zone_id, "rule_id": rule_id, "rule_version": 1, "rule_state": {"phase": "occupied"}, "event": None}]}, fall_detected=False)
        with self.sessions() as session:
            self.assertIsNone(session.get(ZoneRule, rule_id).state_json)
        self._frame(datetime(2026, 10, 10, 12, 0, 1, tzinfo=timezone.utc))
        job = self._claim()
        with self.sessions.begin() as session:
            session.get(ZoneRule, rule_id).deleted_at = datetime.now(timezone.utc)
        self.jobs.complete(job, {"zones": [{"zone_id": zone_id, "rule_id": rule_id, "rule_version": 2, "rule_state": {"phase": "occupied"},
                                            "event": {"event_type": "zone_dwell", "zone": {}}}]}, fall_detected=False)
        with self.sessions() as session:
            self.assertIsNone(session.get(ZoneRule, rule_id).state_json)
            self.assertEqual(0, session.query(ZoneEvent).count())

    def test_events_survive_frame_removal_and_expire(self) -> None:
        zone_id, (rule_id,) = self._zone(("instant", None, None))
        old_frame = self._frame(datetime.now(timezone.utc) - timedelta(days=40))
        new_frame = self._frame(datetime.now(timezone.utc))
        for _ in range(2):
            job = self._claim()
            self.jobs.complete(job, {"zones": [{
                "zone_id": zone_id, "rule_id": rule_id, "rule_version": 1,
                "event": {"event_type": "zone_entered", "track_ids": [], "zone": job.zones[0].snapshot()},
            }]}, fall_detected=False)
        with self.sessions() as session:
            # Старое событие удалено при записи следующего результата.
            self.assertEqual([new_frame], [item.frame_id for item in session.query(ZoneEvent)])
        with self.sessions.begin() as session:
            session.delete(session.get(CapturedFrame, new_frame))
        with self.sessions() as session:
            remaining = list(session.query(ZoneEvent))
            self.assertEqual(1, len(remaining))
            self.assertIsNone(remaining[0].frame_id)
        self.assertNotEqual(old_frame, new_frame)


if __name__ == "__main__":
    unittest.main()
