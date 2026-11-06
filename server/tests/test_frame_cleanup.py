"""Cleanup tests use disposable databases and media directories only."""
import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import select

import test_api_flow as flow
from test_monitoring import POSE
from terentiy_server.application.frame_cleanup import FrameCleanupService
from terentiy_server.config.settings import FrameCleanupConfig
from terentiy_server.persistence.entities import AgentMlLease, CapturedFrame, MediaAsset, MlJob
from dataclasses import replace
from terentiy_server.persistence.sqlalchemy_unit_of_work import SqlAlchemyUnitOfWork
from terentiy_server.persistence.repositories.cleanup import SqlAlchemyCleanupRepository


class FrameCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flow = flow.ApiFlowTests()
        self.flow.setUp()
        self.addCleanup(self.flow.tearDown)
        self.flow._start_test_binding()
        self.flow._analyze_binding_frame(POSE)
        self.validated = self.flow._analyze_binding_frame(POSE)
        self.uows = lambda: SqlAlchemyUnitOfWork(self.flow.sessions)
        self.storage = self.flow.agents.storage
        self.cleanup = FrameCleanupService(self.uows, self.storage, FrameCleanupConfig())

    def tick(self) -> None:
        with patch("terentiy_server.application.frame_cleanup.utc_now", return_value=datetime.now(timezone.utc) + timedelta(seconds=120)):
            self.cleanup.tick()

    def upload(self) -> str:
        frame_id = str(uuid4())
        response = self.flow.client.post(self.flow.binding_agent_url + "/frames", headers=self.flow.binding_agent_headers,
            data={"metadata": json.dumps({"frame_id": frame_id, "camera_id": "door-camera", "captured_at": datetime.now(timezone.utc).isoformat(), "width": 100, "height": 100})},
            files={"image": ("frame.jpg", b"\xff\xd8minimal-jpeg", "image/jpeg")})
        self.assertEqual(202, response.status_code, response.text)
        return frame_id

    def test_completed_frame_keeps_only_technical_marker(self) -> None:
        frame_id = self.upload()
        job = self.flow.jobs.claim_next()
        analysis = {"people": [{"bbox_xyxy": [1, 2, 30, 40]}], "poses": [], "fall": {"detected": True}}
        self.flow.jobs.save_analysis_result(job, analysis, True)
        self.flow.jobs.complete(job, analysis, fall_detected=True)
        with self.uows() as uow:
            self.assertEqual({"processing_state": "completed"}, uow.frames.frame(frame_id).analysis)
            # Existing mobile fall-event responses still require this analysis.
            self.assertEqual(analysis, uow.events.event_for_frame(frame_id).analysis)

    def test_retained_old_reference_frame_analysis_is_minimized(self) -> None:
        with self.uows() as uow:
            uow.frames.set_frame_analysis(self.flow.binding_reference_frame, {"people": [{"bbox_xyxy": [1, 2, 30, 40]}], "poses": []})
        self.tick()
        with self.uows() as uow:
            self.assertEqual({"processing_state": "completed"}, uow.frames.frame(self.flow.binding_reference_frame).analysis)
            self.assertEqual("", uow.identity.household("house-1").name)

    def test_ordinary_stream_remains_bounded_and_reference_images_stay_available(self) -> None:
        for _ in range(2):
            for _ in range(10):
                latest = self.flow._analyze_binding_frame({"people": []})
            self.tick()
            with self.flow.sessions() as session:
                frames = list(session.scalars(select(CapturedFrame)))
                self.assertEqual({self.flow.binding_reference_frame, self.validated, latest}, {frame.id for frame in frames})
                self.assertEqual(3, len(list(session.scalars(select(MediaAsset)))))
                self.assertEqual([], list(session.scalars(select(MlJob))))
                for frame in frames:
                    media = session.get(MediaAsset, frame.media_id)
                    self.assertTrue(self.storage.read(media.storage_key))
        url = self.flow.binding_agent_url + "/cameras/door-camera/current-frame"
        response = self.flow.client.get(url, headers=self.flow.binding_headers)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(latest, response.json()["frame_id"])
        self.assertEqual(3, len(list(self.storage.root_directory.rglob("*.jpg"))))

    def test_recent_frames_and_unfinished_jobs_are_not_removed(self) -> None:
        recent = self.flow._analyze_binding_frame({"people": []})
        queued = self.upload()
        running = self.flow.jobs.claim_next()
        self.assertIsNotNone(running)
        self.upload()
        # With real current time the grace period keeps all recent data.
        self.cleanup.tick()
        with self.uows() as uow:
            self.assertIsNotNone(uow.frames.frame(recent))
        self.tick()
        with self.uows() as uow:
            self.assertIsNotNone(uow.frames.frame(queued))
            self.assertEqual("running", uow.jobs.job(running.job_id).status)

    def test_alarm_frames_survive_cleanup_and_zone_deletion(self) -> None:
        response = self.flow.client.post(self.flow.binding_zone_url + "/monitoring/enable", headers=self.flow.binding_headers, json={"revision": 1})
        self.assertEqual(200, response.status_code)
        zone_event_frame = self.flow._analyze_binding_frame(POSE)
        fall_frame = self.upload()
        job = self.flow.jobs.claim_next()
        self.flow.jobs.complete(job, {"people": [], "fall": {"detected": True}}, fall_detected=True)
        self.flow.client.delete(self.flow.binding_zone_url, headers=self.flow.binding_headers)
        self.flow._analyze_binding_frame({"people": []})
        self.tick()
        with self.uows() as uow:
            for frame_id in (zone_event_frame, fall_frame):
                frame = uow.frames.frame(frame_id)
                self.assertIsNotNone(frame)
                self.assertTrue(self.storage.read(uow.frames.media(frame.media_id).storage_key))
            self.assertIsNotNone(uow.events.event_for_frame(fall_frame))

    def test_file_deletion_failure_keeps_retryable_metadata(self) -> None:
        ordinary = self.flow._analyze_binding_frame({"people": []})
        with self.uows() as uow:
            media_id = uow.frames.frame(ordinary).media_id
            key = uow.frames.media(media_id).storage_key
        self.flow._analyze_binding_frame({"people": []})
        with patch.object(self.storage, "delete", side_effect=OSError("disk busy")), self.assertLogs("terentiy_server.application.frame_cleanup", level="ERROR"):
            self.tick()
        with self.uows() as uow:
            self.assertIsNone(uow.frames.frame(ordinary))
            self.assertIsNotNone(uow.frames.media(media_id))
        self.assertTrue(self.storage.read(key))
        self.tick()
        with self.uows() as uow:
            self.assertIsNone(uow.frames.media(media_id))
        with self.assertRaises(FileNotFoundError):
            self.storage.read(key)

    def test_core_completion_cannot_be_collected_before_zone_processing_finishes(self) -> None:
        self.upload()
        job = self.flow.jobs.claim_next()
        original = self.flow.jobs._process_zones

        def paused(frame, analysis):
            self.upload()
            self.tick()
            with self.uows() as uow:
                self.assertIsNotNone(uow.frames.frame(frame.id))
            original(frame, analysis)

        with patch.object(self.flow.jobs, "_process_zones", side_effect=paused):
            self.flow.jobs.complete(job, {"people": []}, fall_detected=False)

    def test_failed_frame_without_alarm_is_removed(self) -> None:
        failed = self.upload()
        for _ in range(3):
            job = self.flow.jobs.claim_next()
            self.flow.jobs.fail(job, "bad image")
        self.flow._analyze_binding_frame({"people": []})
        self.tick()
        with self.uows() as uow:
            self.assertIsNone(uow.frames.frame(failed))
            self.assertIsNone(uow.jobs.job(job.job_id))

    def test_unsaved_fall_checkpoint_is_not_discarded(self) -> None:
        frame_id = self.upload()
        for _ in range(3):
            job = self.flow.jobs.claim_next()
            self.flow.jobs.save_analysis_result(job, {"people": [], "fall": {"detected": True}}, True)
            self.flow.jobs.fail(job, "unable to save fall")
        self.flow._analyze_binding_frame({"people": []})
        self.tick()
        with self.uows() as uow:
            self.assertIsNotNone(uow.frames.frame(frame_id))

    def test_abandoned_postprocessing_is_collected_after_lease_expiry(self) -> None:
        frame_id = self.upload()
        job = self.flow.jobs.claim_next()
        with self.uows() as uow:
            frame = uow.frames.frame(frame_id)
            uow.frames.set_frame_analysis(frame_id, {"people": []})
            uow.jobs.save_job(replace(uow.jobs.job(job.job_id), status="completed", completed_at=None))
        with self.flow.sessions.begin() as session:
            session.get(AgentMlLease, frame.agent_id).expires_at = datetime.now(timezone.utc) - timedelta(seconds=120)
        self.upload()
        self.tick()
        with self.uows() as uow:
            self.assertIsNone(uow.frames.frame(frame_id))
        with patch.object(self.flow.jobs.zone_frames, "process") as process, self.assertLogs("terentiy_server.application.ml_queue", level="WARNING"):
            self.flow.jobs._process_zones(frame, {"people": []})
        process.assert_not_called()

    def test_database_rollback_does_not_delete_files(self) -> None:
        frame_id = self.flow._analyze_binding_frame({"people": []})
        with self.uows() as uow:
            key = uow.frames.media(uow.frames.frame(frame_id).media_id).storage_key
        self.flow._analyze_binding_frame({"people": []})
        original = SqlAlchemyCleanupRepository.remove_ordinary_frames

        def broken(repository, *args):
            original(repository, *args)
            raise RuntimeError("transaction failed")

        with patch.object(SqlAlchemyCleanupRepository, "remove_ordinary_frames", broken), self.assertLogs("terentiy_server.application.frame_cleanup", level="ERROR"):
            self.tick()
        with self.uows() as uow:
            self.assertIsNotNone(uow.frames.frame(frame_id))
        self.assertTrue(self.storage.read(key))
        self.tick()
        with self.uows() as uow:
            self.assertIsNone(uow.frames.frame(frame_id))
