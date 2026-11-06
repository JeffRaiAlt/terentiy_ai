from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import Mock
from datetime import datetime, timezone

from terentiy_server.application.service_interfaces import MlWorkItem
from terentiy_server.application.worker import MlWorkerService
from terentiy_server.application.common import RetryableDatabaseError


ITEM = MlWorkItem("job-1", "frame-1", "agent-1", "camera-1", datetime.now(timezone.utc), "media-1", "frames/frame-1.jpg", 1)


class _Queue:
    def __init__(self, items: list[MlWorkItem]) -> None:
        self.items, self.completed, self.failed, self.abandoned, self.released = items, [], [], [], False

    def claim_next(self) -> MlWorkItem | None:
        return self.items.pop(0) if self.items else None

    def read_media(self, item: MlWorkItem) -> bytes:
        return b"jpeg"

    def analysis_result(self, item: MlWorkItem):
        return None

    def save_analysis_result(self, item: MlWorkItem, analysis, fall_detected) -> None:
        pass

    def complete(self, item: MlWorkItem, analysis: dict[str, object], *, fall_detected: bool) -> dict[str, str | None]:
        self.completed.append((item, analysis, fall_detected))
        return {"event_id": "event-1", "command_id": "command-1"}

    def fail(self, item: MlWorkItem, error: str) -> bool:
        self.failed.append((item, error))
        return True

    def abandon(self, item: MlWorkItem) -> None:
        self.abandoned.append(item)

    def release(self) -> None:
        self.released = True


class _Analyzer:
    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure

    def analyze(self, item: MlWorkItem, content: bytes) -> tuple[dict[str, object], bool]:
        if self.failure:
            raise self.failure
        return {"people": []}, False


class _Diagnostics:
    def __init__(self) -> None:
        self.events: list[str] = []

    def append(self, event_type: str, payload: dict[str, object]) -> None:
        self.events.append(event_type)


class MlWorkerServiceTests(unittest.TestCase):
    def test_transient_claim_failure_does_not_stop_worker(self) -> None:
        queue = _Queue([])
        queue.claim_next = Mock(side_effect=[RetryableDatabaseError("busy"), ITEM])
        worker = MlWorkerService(queue, _Analyzer(), _Diagnostics())
        with self.assertLogs("terentiy_server.application.worker", level="WARNING"):
            self.assertFalse(worker.process_next())
        self.assertTrue(worker.process_next())
        self.assertEqual(1, len(queue.completed))

    def test_transient_write_failure_retries_current_result_without_reclaim(self) -> None:
        queue = _Queue([ITEM])
        queue.complete = Mock(side_effect=[RetryableDatabaseError("busy"), {"event_id": "event-1", "command_id": "command-1"}])
        analyzer = Mock()
        analyzer.analyze.return_value = ({"fall": {"detected": True}}, True)
        worker = MlWorkerService(queue, analyzer, _Diagnostics())
        with self.assertLogs("terentiy_server.application.worker", level="WARNING"):
            self.assertFalse(worker.process_next())
        self.assertTrue(worker.process_next())
        self.assertEqual(1, analyzer.analyze.call_count)
        self.assertEqual([], queue.failed)

    def test_checkpoint_write_retry_does_not_rerun_analyzer(self) -> None:
        queue = _Queue([ITEM, replace(ITEM, attempt=2)])
        queue.save_analysis_result = Mock(side_effect=[RuntimeError("checkpoint unavailable"), None])
        analyzer = Mock()
        analyzer.analyze.return_value = ({"fall": {"detected": True}}, True)
        worker = MlWorkerService(queue, analyzer, _Diagnostics())
        with self.assertLogs("terentiy_server.application.worker", level="ERROR"):
            self.assertTrue(worker.process_next())
        self.assertTrue(worker.process_next())
        self.assertEqual(1, analyzer.analyze.call_count)
        self.assertTrue(queue.completed[0][2])

    def test_processes_claimed_job_and_persists_result(self) -> None:
        queue, diagnostics = _Queue([ITEM]), _Diagnostics()
        worker = MlWorkerService(queue, _Analyzer(), diagnostics)

        self.assertTrue(worker.process_next())
        self.assertFalse(worker.process_next())
        self.assertEqual([(ITEM, {"people": []}, False)], queue.completed)
        self.assertEqual(["ml_job_claimed", "ml_job_persisted"], diagnostics.events)

    def test_marks_job_failed_when_analyzer_raises(self) -> None:
        queue, diagnostics = _Queue([ITEM]), _Diagnostics()
        worker = MlWorkerService(queue, _Analyzer(RuntimeError("bad jpeg")), diagnostics)

        self.assertTrue(worker.process_next())
        self.assertEqual([(ITEM, "bad jpeg")], queue.failed)
        self.assertEqual(["ml_job_claimed", "ml_job_failed"], diagnostics.events)

    def test_keyboard_interrupt_keeps_current_job_for_abandon(self) -> None:
        queue, diagnostics = _Queue([ITEM]), _Diagnostics()
        worker = MlWorkerService(queue, _Analyzer(KeyboardInterrupt()), diagnostics)

        with self.assertRaises(KeyboardInterrupt):
            worker.process_next()
        worker.abandon_current()
        worker.release()

        self.assertEqual([ITEM], queue.abandoned)
        self.assertTrue(queue.released)
        self.assertEqual(["ml_job_claimed", "ml_job_abandoned"], diagnostics.events)
