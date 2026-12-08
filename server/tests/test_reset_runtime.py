"""Runtime reset uses disposable database/media and preserves working identities."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import func, select

import test_api_flow as flow
from test_monitoring import POSE
from terentiy_server.persistence.entities import (
    AccessToken, Agent, CapturedFrame, Household, MediaAsset, MlJob, MobileDevice,
    FallEvent, MonitoringEvent, Zone, ZoneBinding,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanup_fall_events import _reset_runtime


class RuntimeResetTests(unittest.TestCase):
    def setUp(self):
        self.flow = flow.ApiFlowTests()
        self.flow.setUp()
        self.addCleanup(self.flow.tearDown)
        self.flow._start_test_binding()
        self.flow._analyze_binding_frame(POSE)
        self.validated = self.flow._analyze_binding_frame(POSE)
        response = self.flow.client.post(self.flow.binding_zone_url + "/monitoring/enable", headers=self.flow.binding_headers, json={"revision": 1})
        self.assertEqual(200, response.status_code, response.text)
        self.ordinary = self.flow._analyze_binding_frame({"people": []})
        with self.flow.sessions.begin() as session:
            frame = session.get(CapturedFrame, self.ordinary)
            agent = session.get(Agent, frame.agent_id)
            now = datetime.now(timezone.utc)
            session.add(FallEvent(id="test-fall", agent_id=agent.id, frame_id=frame.id,
                                  captured_at=now, status="new", analysis_json={}, created_at=now))
            session.add(MonitoringEvent(id="test-monitoring", household_id=agent.household_id,
                                       agent_id=agent.id, camera_id=frame.camera_id, kind="zone_enter",
                                       triggered_at=now, payload_json={"frame_id": frame.id, "frame_media_id": frame.media_id}))
        self.settings = SimpleNamespace(storage=SimpleNamespace(root_directory=self.flow.agents.storage.root_directory))

    def counts(self):
        with self.flow.sessions() as session:
            return {model: session.scalar(select(func.count()).select_from(model)) for model in (
                Household, Agent, AccessToken, MobileDevice, CapturedFrame, MediaAsset, MlJob, FallEvent, MonitoringEvent, Zone, ZoneBinding,
            )}

    def test_dry_run_keeps_database_and_files(self):
        before = self.counts()
        files = set(self.flow.agents.storage.root_directory.rglob("*.jpg"))
        _reset_runtime(self.settings, self.flow.sessions, False)
        self.assertEqual(before, self.counts())
        self.assertEqual(files, set(self.flow.agents.storage.root_directory.rglob("*.jpg")))

    def test_reset_keeps_registration_and_zone_images(self):
        before = self.counts()
        with self.flow.sessions() as session:
            ordinary_key = session.get(MediaAsset, session.get(CapturedFrame, self.ordinary).media_id).storage_key
        _reset_runtime(self.settings, self.flow.sessions, True)
        after = self.counts()
        for model in (Household, Agent, AccessToken, MobileDevice, Zone, ZoneBinding):
            self.assertGreater(before[model], 0)
            self.assertEqual(before[model], after[model])
        self.assertEqual(0, after[MlJob])
        self.assertEqual(0, after[MonitoringEvent])
        self.assertEqual(0, after[FallEvent])
        with self.flow.sessions() as session:
            self.assertIsNone(session.get(CapturedFrame, self.ordinary))
            for frame_id in (self.flow.binding_reference_frame, self.validated):
                frame = session.get(CapturedFrame, frame_id)
                self.assertIsNotNone(frame)
                self.assertTrue(self.flow.agents.storage.read(session.get(MediaAsset, frame.media_id).storage_key))
        self.assertFalse((self.flow.agents.storage.root_directory / ordinary_key).exists())
        response = self.flow.client.get(self.flow.binding_zone_url, headers=self.flow.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        # A second pass is harmless and the agent token still accepts new uploads.
        _reset_runtime(self.settings, self.flow.sessions, True)
        self.flow._analyze_binding_frame({"people": []})
