"""Оркестрация одной ML-задачи без runtime-loop, сигналов и ML-провайдеров."""
from __future__ import annotations

import logging

from terentiy_server.application.service_interfaces import MlDiagnosticService, MlFrameAnalyzer, MlQueueService, MlWorkItem


LOGGER = logging.getLogger(__name__)


class MlWorkerService:
    """Соединяет очередь, анализатор и диагностику в один use-case worker-а."""

    def __init__(self, jobs: MlQueueService, analyzer: MlFrameAnalyzer, diagnostics: MlDiagnosticService) -> None:
        self.jobs, self.analyzer, self.diagnostics = jobs, analyzer, diagnostics
        self._current: MlWorkItem | None = None

    def process_next(self) -> bool:
        """Обработать одну job и вернуть ``False``, когда очередь пуста.

        ``KeyboardInterrupt`` намеренно не перехватывается: runtime-host вызовет
        ``abandon_current`` и вернёт lease/задачу в очередь.
        """
        item = self.jobs.claim_next()
        if item is None:
            return False
        self._current = item
        self.diagnostics.append("ml_job_claimed", {
            "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
            "camera_id": item.camera_id, "captured_at": item.captured_at, "attempt": item.attempt,
        })
        try:
            analysis, fall_detected = self.analyzer.analyze(item, self.jobs.read_media(item))
            result = self.jobs.complete(item, analysis, fall_detected=fall_detected)
        except Exception as error:
            self.diagnostics.append("ml_job_failed", {
                "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
                "attempt": item.attempt, "error": str(error),
            })
            LOGGER.exception("ML job failed | job_id=%s | error=%s", item.job_id, error)
            self.jobs.fail(item, str(error))
            self._current = None
            return True
        self.diagnostics.append("ml_job_persisted", {
            "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
            "fall_detected": fall_detected, "event_id": result["event_id"], "command_id": result["command_id"],
        })
        LOGGER.info("ML job completed | job_id=%s | frame_id=%s | fall=%s | event_id=%s", item.job_id, item.frame_id, fall_detected, result["event_id"])
        self._current = None
        return True

    def abandon_current(self) -> None:
        """Вернуть прерванную task в очередь при втором сигнале остановки."""
        if self._current is None:
            return
        item = self._current
        self.diagnostics.append("ml_job_abandoned", {
            "job_id": item.job_id, "frame_id": item.frame_id,
            "agent_id": item.agent_id, "attempt": item.attempt,
        })
        LOGGER.warning("ML worker force stop | abandoning job_id=%s", item.job_id)
        self.jobs.abandon(item)
        self._current = None

    def release(self) -> None:
        self.jobs.release()
