"""HTTP-контракт критических зон и создание zone-событий worker-очередью."""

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
from terentiy_server.application.services import AgentService, IdentityService, MobileReadService, PostgresMlJobQueue, ZoneService
from terentiy_server.config.settings import ClipCommandConfig, HttpConfig, SecurityConfig, WorkerConfig
from terentiy_server.domain.types import ZoneTriggerType
from terentiy_server.persistence.database import create_session_factory
from terentiy_server.persistence.models import Base, CapturedFrame, ZoneEvent, ZoneRule


SQUARE = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]
MORNING = {"from": "08:00", "to": "10:00"}


class ZoneApiTests(unittest.TestCase):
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
        sessions = create_session_factory(self.engine)
        self.sessions = sessions
        from terentiy_server.persistence.storage import FileSystemMediaStorage

        storage = FileSystemMediaStorage(root / "media")
        http = HttpConfig("127.0.0.1", 8080, 8, 8, 30)
        identity = IdentityService(
            sessions,
            InstallationCodeRegistry({
                "INSTALL-TEST": Installation("house-1", "Test household"),
                "INSTALL-OTHER": Installation("house-2", "Other household"),
            }),
            SecurityConfig("test-pepper"),
        )
        self.jobs = PostgresMlJobQueue(sessions, storage, WorkerConfig(0.01, 3, 300), ClipCommandConfig(15, 15), "test-worker")
        self.client = TestClient(create_http_app(
            identity, AgentService(sessions, storage, http), MobileReadService(sessions, storage, http),
            lambda: True, ZoneService(sessions, http),
        ))
        agent = self.client.post("/api/v1/agents/activate", json={
            "installation_code": "INSTALL-TEST", "agent_name": "edge-1", "camera_id": "camera-1", "software_version": "1",
        }).json()
        self.agent_id = agent["agent_id"]
        self.agent_headers = {"Authorization": f"Bearer {agent['device_token']}"}
        self.mobile = self._mobile("INSTALL-TEST", "phone-1")

    def tearDown(self) -> None:
        self.client.close()
        self.engine.dispose()
        self.temporary.cleanup()

    def _mobile(self, code: str, device_id: str) -> dict[str, str]:
        token = self.client.post("/api/v1/mobile/activate", json={
            "installation_code": code, "device_id": device_id, "pin": "123456",
        }).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def _upload_frame(self, number: int, captured_at: datetime) -> str:
        frame_id = f"00000000-0000-0000-0000-{number:012d}"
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

    def _zone_body(self, **overrides: object) -> dict[str, object]:
        body: dict[str, object] = {
            "name": "Плита", "template": "stove", "polygon": SQUARE,
            "rules": [{"trigger": {"type": "dwell", "seconds": 600}}],
        }
        body.update(overrides)
        return body

    def _zones_url(self, *parts: str) -> str:
        return "/".join([f"/api/v1/agents/{self.agent_id}/zones", *parts])

    def test_current_frame_and_zone_crud(self) -> None:
        missing = self.client.get(f"/api/v1/agents/{self.agent_id}/current-frame", headers=self.mobile)
        self.assertEqual(404, missing.status_code)
        self.assertEqual("camera_unavailable", missing.json()["code"])

        frame_id = self._upload_frame(1, datetime.now(timezone.utc))
        current = self.client.get(f"/api/v1/agents/{self.agent_id}/current-frame", headers=self.mobile)
        self.assertEqual(200, current.status_code, current.text)
        self.assertEqual(frame_id, current.json()["frame_id"])
        self.assertEqual(640, current.json()["width"])
        image = self.client.get(f"/api/v1/media/{current.json()['media_id']}", headers=self.mobile)
        self.assertEqual(200, image.status_code)

        # Новая зона сразу с двумя условиями.
        created = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(
            reference_frame_id=frame_id,
            rules=[
                {"trigger": {"type": "instant"}},
                {"trigger": {"type": "dwell", "seconds": 600}, "schedule": {"from": "23:00", "to": "07:00", "timezone": "Europe/Moscow"}},
            ],
        ))
        self.assertEqual(201, created.status_code, created.text)
        zone = created.json()
        self.assertEqual(1, zone["version"])
        self.assertEqual("camera-1", zone["camera_id"])
        self.assertEqual(current.json()["media_id"], zone["reference_media_id"])
        self.assertEqual([{"type": "instant"}, {"type": "dwell", "seconds": 600}], [rule["trigger"] for rule in zone["rules"]])
        # Без дней недели условие действует каждый день. Часовой пояс не
        # хранится в условии: часы считаются по часам дома.
        self.assertEqual({"from": "23:00", "to": "07:00", "days": [1, 2, 3, 4, 5, 6, 7]}, zone["rules"][1]["schedule"])
        self.assertIsNone(zone["last_visit_at"])
        self.assertNotIn("enabled", zone["rules"][0])

        listed = self.client.get(self._zones_url(), headers=self.mobile).json()
        self.assertEqual([zone["zone_id"]], [item["zone_id"] for item in listed["items"]])
        self.assertEqual(1, listed["zones_version"])
        self.assertEqual("Europe/Moscow", listed["timezone"])
        self.assertFalse(listed["timezone_configured"])

        # Изменение места не трогает условия и сохраняет кадр разметки.
        updated = self.client.put(self._zones_url(zone["zone_id"]), headers=self.mobile, json={
            "name": "Плита на кухне", "template": "stove", "polygon": SQUARE, "version": 1,
        })
        self.assertEqual(200, updated.status_code, updated.text)
        self.assertEqual(2, updated.json()["version"])
        self.assertEqual(2, len(updated.json()["rules"]))
        self.assertEqual(current.json()["media_id"], updated.json()["reference_media_id"])

        stale = self.client.put(self._zones_url(zone["zone_id"]), headers=self.mobile, json={
            "name": "X", "polygon": SQUARE, "version": 1,
        })
        self.assertEqual(409, stale.status_code)
        self.assertEqual("zone_version_conflict", stale.json()["code"])

        # Новое условие к существующей зоне, его правка и удаление.
        rule = self.client.post(self._zones_url(zone["zone_id"], "rules"), headers=self.mobile, json={
            "trigger": {"type": "absence", "seconds": 1200},
        })
        self.assertEqual(201, rule.status_code, rule.text)
        rule_id = rule.json()["rule_id"]
        changed = self.client.put(self._zones_url(zone["zone_id"], "rules", rule_id), headers=self.mobile, json={
            "trigger": {"type": "absence", "seconds": 7200},
            "schedule": {"days": [1, 2, 3, 4, 5], "timezone": "Europe/Moscow"}, "version": 1,
        })
        self.assertEqual(200, changed.status_code, changed.text)
        self.assertEqual(7200, changed.json()["trigger"]["seconds"])
        self.assertEqual({"days": [1, 2, 3, 4, 5]}, changed.json()["schedule"])
        self.assertEqual(2, changed.json()["version"])
        stale_rule = self.client.put(self._zones_url(zone["zone_id"], "rules", rule_id), headers=self.mobile, json={
            "trigger": {"type": "instant"}, "version": 1,
        })
        self.assertEqual("zone_rule_version_conflict", stale_rule.json()["code"])
        self.assertEqual(204, self.client.delete(self._zones_url(zone["zone_id"], "rules", rule_id), headers=self.mobile).status_code)
        listed = self.client.get(self._zones_url(), headers=self.mobile).json()
        self.assertEqual(2, len(listed["items"][0]["rules"]))

        deleted = self.client.delete(self._zones_url(zone["zone_id"]), headers=self.mobile)
        self.assertEqual(204, deleted.status_code)
        listed = self.client.get(self._zones_url(), headers=self.mobile).json()
        self.assertEqual([], listed["items"])

    def test_zone_validation_and_limits(self) -> None:
        url = self._zones_url()
        # Ошибки места и ошибки условий различаются кодом.
        invalid_place = [
            self._zone_body(polygon=[[0.2, 0.2], [0.6, 0.6], [0.6, 0.2], [0.2, 0.6]]),
            self._zone_body(polygon=[[0.2, 0.2], [1.5, 0.2], [0.6, 0.6]]),
            self._zone_body(name=""),
            self._zone_body(reference_frame_id="00000000-0000-0000-0000-999999999999"),
        ]
        invalid_rules = [
            self._zone_body(rules=[{"trigger": {"type": "dwell"}}]),
            self._zone_body(rules=[{"trigger": {"type": "instant", "seconds": 30}}]),
            self._zone_body(rules=[{"trigger": {"type": "teleport"}}]),
            self._zone_body(rules=[{"trigger": {"type": "instant"}}] * 6),
            self._zone_body(rules="instant"),
            self._zone_body(rules=[{"trigger": {"type": "instant"}, "schedule": {"from": "25:00", "to": "07:00"}}]),
            self._zone_body(rules=[{"trigger": {"type": "dwell", "seconds": 14_401}}]),
            self._zone_body(rules=[{"trigger": {"type": "instant"}, "schedule": {"days": []}}]),
            self._zone_body(rules=[{"trigger": {"type": "instant"}, "schedule": {"days": [8]}}]),
            # «Не посетил в окне» без окна и с лишними секундами.
            self._zone_body(rules=[{"trigger": {"type": "missed_window"}}]),
            self._zone_body(rules=[{"trigger": {"type": "missed_window", "seconds": 60}, "schedule": MORNING}]),
            # «Не посещал N дней»: только целые сутки от 1 до 30 и без расписания.
            self._zone_body(rules=[{"trigger": {"type": "no_visit", "seconds": 3600}}]),
            self._zone_body(rules=[{"trigger": {"type": "no_visit", "seconds": 31 * 86_400}}]),
            self._zone_body(rules=[{"trigger": {"type": "no_visit", "seconds": 86_400}, "schedule": MORNING}]),
        ]
        for code, bodies in (("invalid_zone", invalid_place), ("invalid_zone_rule", invalid_rules)):
            for body in bodies:
                response = self.client.post(url, headers=self.mobile, json=body)
                self.assertEqual(422, response.status_code, body)
                self.assertEqual(code, response.json()["code"], body)
        # Зона без условий допустима: условия можно добавить позже.
        empty = self.client.post(url, headers=self.mobile, json=self._zone_body(rules=[]))
        self.assertEqual(201, empty.status_code)
        for _ in range(5):
            self.client.post(self._zones_url(empty.json()["zone_id"], "rules"), headers=self.mobile, json={"trigger": {"type": "instant"}})
        too_many = self.client.post(self._zones_url(empty.json()["zone_id"], "rules"), headers=self.mobile, json={"trigger": {"type": "instant"}})
        self.assertEqual("zone_rule_limit_reached", too_many.json()["code"])
        for _ in range(9):
            self.assertEqual(201, self.client.post(url, headers=self.mobile, json=self._zone_body()).status_code)
        limit = self.client.post(url, headers=self.mobile, json=self._zone_body())
        self.assertEqual(422, limit.status_code)
        self.assertEqual("zone_limit_reached", limit.json()["code"])

    def test_other_household_cannot_see_or_change_zones(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body()).json()
        rule_id = zone["rules"][0]["rule_id"]
        stranger = self._mobile("INSTALL-OTHER", "phone-2")
        for response in (
            self.client.get(self._zones_url(), headers=stranger),
            self.client.get(f"/api/v1/agents/{self.agent_id}/current-frame", headers=stranger),
            self.client.post(self._zones_url(), headers=stranger, json=self._zone_body()),
            self.client.delete(self._zones_url(zone["zone_id"]), headers=stranger),
            self.client.post(self._zones_url(zone["zone_id"], "rules"), headers=stranger, json={"trigger": {"type": "instant"}}),
            self.client.delete(self._zones_url(zone["zone_id"], "rules", rule_id), headers=stranger),
        ):
            self.assertEqual(404, response.status_code)
        self.assertEqual(401, self.client.get(self._zones_url(), headers=self.agent_headers).status_code)

    def test_worker_receives_each_rule_and_creates_events_in_feed(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(
            name="Окно", template="window",
            rules=[{"trigger": {"type": "instant"}}, {"trigger": {"type": "dwell", "seconds": 60}}],
        )).json()
        instant_rule, dwell_rule = zone["rules"][0]["rule_id"], zone["rules"][1]["rule_id"]
        captured_at = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
        frame_id = self._upload_frame(2, captured_at)

        job = self.jobs.claim_next()
        assert job is not None
        # Оба условия приходят worker-у с одним и тем же контуром.
        self.assertEqual([instant_rule, dwell_rule], [item.rule_id for item in job.zones])
        self.assertEqual({zone["zone_id"]}, {item.zone_id for item in job.zones})
        self.assertIs(ZoneTriggerType.INSTANT, job.zones[0].trigger_type)

        snapshot = job.zones[0].snapshot()
        analysis = {
            "fall": {"detected": False},
            "zones": [
                {
                    "zone_id": zone["zone_id"], "rule_id": instant_rule, "zone_version": 1, "state": "occupied",
                    "points": [{"track_id": 3, "x": 0.4, "y": 0.4, "source": "ankles", "quality": "full"}],
                    "event": {"event_type": "zone_entered", "occupied_since": "2026-10-10T11:59:59Z", "left_at": None, "track_ids": [3], "zone": snapshot},
                },
                {"zone_id": zone["zone_id"], "rule_id": dwell_rule, "state": "occupied", "points": [], "event": None},
            ],
        }
        self.jobs.complete(job, analysis, fall_detected=False)

        # Переименование после события не меняет карточку прошлого события.
        self.client.put(self._zones_url(zone["zone_id"]), headers=self.mobile, json={"name": "Балкон", "polygon": SQUARE, "version": 1})
        feed = self.client.get("/api/v1/events", headers=self.mobile)
        self.assertEqual(200, feed.status_code, feed.text)
        items = feed.json()["items"]
        self.assertEqual(1, len(items))
        item = items[0]
        self.assertEqual("zone_entered", item["event_type"])
        self.assertEqual(frame_id, item["frame_id"])
        self.assertIsNone(item["clip_media_id"])
        self.assertEqual("Окно", item["zone"]["name"])
        self.assertEqual(instant_rule, item["zone"]["rule_id"])
        self.assertEqual({"type": "instant"}, item["zone"]["trigger"])
        self.assertEqual("2026-10-10T11:59:59Z", item["zone"]["occupied_since"])
        only_falls = self.client.get("/api/v1/events", headers=self.mobile, params={"event_type": "possible_fall"})
        self.assertEqual([], only_falls.json()["items"])
        self.assertEqual(422, self.client.get("/api/v1/events", headers=self.mobile, params={"event_type": "nope"}).status_code)

    def test_check_rules_are_accepted(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(name="Кухня", rules=[
            {"trigger": {"type": "missed_window"}, "schedule": MORNING},
            {"trigger": {"type": "missed_window"}, "schedule": {"days": [6, 7], "timezone": "Europe/Moscow"}},
            {"trigger": {"type": "no_visit", "seconds": 3 * 86_400}},
            {"trigger": {"type": "dwell", "seconds": 7200}},
        ]))
        self.assertEqual(201, zone.status_code, zone.text)
        triggers = [rule["trigger"] for rule in zone.json()["rules"]]
        self.assertEqual({"type": "missed_window"}, triggers[0])
        self.assertEqual({"type": "no_visit", "seconds": 259_200}, triggers[2])

    def test_worker_keeps_check_progress_and_last_visit_in_database(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(name="Кухня", rules=[
            {"trigger": {"type": "missed_window"}, "schedule": MORNING},
        ])).json()
        rule_id = zone["rules"][0]["rule_id"]
        self._upload_frame(4, datetime(2026, 10, 10, 6, 0, tzinfo=timezone.utc))
        job = self.jobs.claim_next()
        assert job is not None
        self.assertIsNone(job.zones[0].state)
        progress = {"window_start": "2026-10-10T05:00:00Z", "window_end": "2026-10-10T07:00:00Z", "visited": True, "skip": False, "uncovered": 0.0, "last_frame_at": "2026-10-10T06:00:00Z"}
        self.jobs.complete(job, {"zones": [{
            "zone_id": zone["zone_id"], "rule_id": rule_id, "rule_version": 1, "state": "checking", "points": [],
            "rule_state": progress, "visit_at": "2026-10-10T05:59:30Z", "event": None,
        }]}, fall_detected=False)
        listed = self.client.get(self._zones_url(), headers=self.mobile).json()["items"][0]
        self.assertEqual("2026-10-10T05:59:30Z", listed["last_visit_at"])

        # Следующий claim продолжает проверку с того же места — даже другим worker.
        self._upload_frame(5, datetime(2026, 10, 10, 7, 1, tzinfo=timezone.utc))
        job = self.jobs.claim_next()
        assert job is not None
        self.assertEqual(progress, job.zones[0].state)
        event = {
            "event_type": "zone_unverified", "occupied_since": None, "left_at": None,
            "period_start": "2026-10-10T05:00:00Z", "period_end": "2026-10-10T07:00:00Z", "uncovered_seconds": 1800.0,
            "track_ids": [], "zone": job.zones[0].snapshot(),
        }
        self.jobs.complete(job, {"zones": [{
            "zone_id": zone["zone_id"], "rule_id": rule_id, "rule_version": 1, "state": "checking", "points": [],
            "rule_state": {"last_frame_at": "2026-10-10T07:01:00Z"}, "event": event,
        }]}, fall_detected=False)
        item = self.client.get("/api/v1/events", headers=self.mobile).json()["items"][0]
        self.assertEqual("zone_unverified", item["event_type"])
        self.assertEqual("2026-10-10T05:00:00Z", item["zone"]["period_start"])
        self.assertEqual("2026-10-10T07:00:00Z", item["zone"]["period_end"])
        self.assertEqual(1800.0, item["analysis"]["uncovered_seconds"])
        self.assertNotIn("rule_state", item["analysis"]["zone"])

        # Изменённое условие проверяется заново, а результат старой версии не сохраняется.
        self._upload_frame(6, datetime(2026, 10, 10, 7, 2, tzinfo=timezone.utc))
        job = self.jobs.claim_next()
        assert job is not None
        self.client.put(self._zones_url(zone["zone_id"], "rules", rule_id), headers=self.mobile, json={
            "trigger": {"type": "missed_window"}, "schedule": {"from": "09:00", "to": "11:00", "timezone": "Europe/Moscow"}, "version": 1,
        })
        self.jobs.complete(job, {"zones": [{
            "zone_id": zone["zone_id"], "rule_id": rule_id, "rule_version": 1, "rule_state": {"stale": True}, "event": None,
        }]}, fall_detected=False)
        self._upload_frame(7, datetime(2026, 10, 10, 7, 3, tzinfo=timezone.utc))
        job = self.jobs.claim_next()
        assert job is not None
        self.assertIsNone(job.zones[0].state)
        self.assertEqual(2, job.zones[0].rule_version)

    def test_deleted_rule_between_claim_and_complete_gets_no_event(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(rules=[{"trigger": {"type": "instant"}}])).json()
        rule_id = zone["rules"][0]["rule_id"]
        self._upload_frame(3, datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc) + timedelta(seconds=1))
        job = self.jobs.claim_next()
        assert job is not None
        self.client.delete(self._zones_url(zone["zone_id"], "rules", rule_id), headers=self.mobile)
        self.jobs.complete(job, {"zones": [{"zone_id": zone["zone_id"], "rule_id": rule_id, "event": {"event_type": "zone_entered", "zone": {}}}]}, fall_detected=False)
        self.assertEqual([], self.client.get("/api/v1/events", headers=self.mobile).json()["items"])


    def test_home_timezone_is_shared_by_all_schedules(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(rules=[
            {"trigger": {"type": "missed_window"}, "schedule": MORNING},
        ])).json()
        settings_url = f"/api/v1/agents/{self.agent_id}/zone-settings"
        bad = self.client.put(settings_url, headers=self.mobile, json={"timezone": "Mars/Base"})
        self.assertEqual("invalid_zone_settings", bad.json()["code"])
        saved = self.client.put(settings_url, headers=self.mobile, json={"timezone": "Asia/Yekaterinburg"})
        self.assertEqual(200, saved.status_code, saved.text)
        self.assertEqual({"timezone": "Asia/Yekaterinburg", "timezone_configured": True}, {k: saved.json()[k] for k in ("timezone", "timezone_configured")})
        listed = self.client.get(self._zones_url(), headers=self.mobile).json()
        self.assertEqual("Asia/Yekaterinburg", listed["timezone"])
        self.assertEqual(2, listed["zones_version"])
        stranger = self._mobile("INSTALL-OTHER", "phone-2")
        self.assertEqual(404, self.client.put(settings_url, headers=stranger, json={"timezone": "UTC"}).status_code)
        # Worker считает окно по часам дома, а не по поясу телефона.
        self._upload_frame(8, datetime(2026, 10, 10, 3, 0, tzinfo=timezone.utc))
        job = self.jobs.claim_next()
        assert job is not None
        self.assertEqual(zone["rules"][0]["rule_id"], job.zones[0].rule_id)
        self.assertEqual("Asia/Yekaterinburg", job.zones[0].schedule.timezone)

    def test_zone_and_rules_are_saved_in_one_transaction(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(rules=[
            {"trigger": {"type": "instant"}},
            {"trigger": {"type": "dwell", "seconds": 600}},
            {"trigger": {"type": "absence", "seconds": 1200}},
        ])).json()
        instant, dwell, absence = (rule["rule_id"] for rule in zone["rules"])
        url = self._zones_url(zone["zone_id"])
        # Неизвестный rule_id: ничего не меняется, включая место.
        failed = self.client.put(url, headers=self.mobile, json={
            "name": "Другое", "polygon": SQUARE, "version": 1,
            "rules": [{"rule_id": "00000000-0000-0000-0000-000000000000", "trigger": {"type": "instant"}}],
        })
        self.assertEqual(422, failed.status_code)
        self.assertEqual("invalid_zone_rule", failed.json()["code"])
        unchanged = self.client.get(self._zones_url(), headers=self.mobile).json()["items"][0]
        self.assertEqual(("Плита", 1, 3), (unchanged["name"], unchanged["version"], len(unchanged["rules"])))
        # Оставить «сразу», изменить «дольше», убрать «не вернулся», добавить «не заходил».
        saved = self.client.put(url, headers=self.mobile, json={
            "name": "Кухня", "polygon": SQUARE, "version": 1,
            "rules": [
                {"rule_id": instant, "trigger": {"type": "instant"}},
                {"rule_id": dwell, "trigger": {"type": "dwell", "seconds": 7200}},
                {"trigger": {"type": "no_visit", "seconds": 86_400}},
            ],
        })
        self.assertEqual(200, saved.status_code, saved.text)
        rules = {rule["trigger"]["type"]: rule for rule in saved.json()["rules"]}
        self.assertEqual({"instant", "dwell", "no_visit"}, set(rules))
        self.assertEqual((instant, 1), (rules["instant"]["rule_id"], rules["instant"]["version"]))
        self.assertEqual((dwell, 2, 7200), (rules["dwell"]["rule_id"], rules["dwell"]["version"], rules["dwell"]["trigger"]["seconds"]))
        self.assertNotIn(absence, {rule["rule_id"] for rule in saved.json()["rules"]})
        self.assertEqual("Кухня", saved.json()["name"])

    def test_events_survive_frame_removal_and_expire_after_retention(self) -> None:
        zone = self.client.post(self._zones_url(), headers=self.mobile, json=self._zone_body(rules=[{"trigger": {"type": "instant"}}])).json()
        rule_id = zone["rules"][0]["rule_id"]
        old_frame = self._upload_frame(10, datetime.now(timezone.utc) - timedelta(days=40))
        new_frame = self._upload_frame(11, datetime.now(timezone.utc))
        for _ in range(2):
            job = self.jobs.claim_next()
            assert job is not None
            snapshot = job.zones[0].snapshot()
            self.jobs.complete(job, {"zones": [{
                "zone_id": zone["zone_id"], "rule_id": rule_id, "rule_version": 1, "state": "occupied", "points": [],
                "rule_state": {"phase": "occupied"},
                "event": {"event_type": "zone_entered", "occupied_since": None, "left_at": None, "track_ids": [], "zone": snapshot},
            }]}, fall_detected=False)
        with self.sessions() as session:
            # Старое событие удалено при записи следующего результата, свежее осталось.
            self.assertEqual([new_frame], [event.frame_id for event in session.query(ZoneEvent)])
            # Снимок состояния пишется в условие, но не в кадр.
            self.assertEqual({"phase": "occupied"}, session.get(ZoneRule, rule_id).state_json)
            self.assertNotIn("rule_state", session.get(CapturedFrame, new_frame).analysis_json["zones"][0])
        with self.sessions.begin() as session:
            session.delete(session.get(CapturedFrame, new_frame))
        item = self.client.get("/api/v1/events", headers=self.mobile).json()["items"][0]
        self.assertEqual("zone_entered", item["event_type"])
        self.assertIsNone(item["frame_id"])
        self.assertIsNone(item["frame_media_id"])
        self.assertNotEqual(old_frame, new_frame)


if __name__ == "__main__":
    unittest.main()
