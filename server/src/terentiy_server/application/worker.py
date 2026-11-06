"""Оркестрация одной ML-задачи без runtime-loop, сигналов и ML-провайдеров."""
from __future__ import annotations

import logging
from typing import Any
from terentiy_server.diagnostics.frame_context import frame_context
from terentiy_server.application.common import RetryableDatabaseError

from terentiy_server.application.service_interfaces import MlDiagnosticService, MlFrameAnalyzer, MlQueueService, MlWorkItem


LOGGER = logging.getLogger(__name__)


class MlWorkerService:
    """Соединяет очередь, анализатор и диагностику в один use-case worker-а."""

    def __init__(self, jobs: MlQueueService, analyzer: MlFrameAnalyzer, diagnostics: MlDiagnosticService) -> None:
        self.jobs, self.analyzer, self.diagnostics = jobs, analyzer, diagnostics
        self._current: MlWorkItem | None = None
        self._results: dict[str, tuple[dict[str, Any], bool]] = {}

    def _analysis(self, item: MlWorkItem) -> tuple[dict[str, Any], bool]:
        result = self._results.get(item.job_id) or self.jobs.analysis_result(item)
        if result is None:
            content = self.jobs.read_media(item)
            LOGGER.info("ML analysis started | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt)
            result = self.analyzer.analyze(item, content)
            LOGGER.info("ML analysis completed | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt)
        else:
            LOGGER.info("ML analysis reused | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt)
        self._results[item.job_id] = result
        self.jobs.save_analysis_result(item, *result)
        return result

    def process_next(self) -> bool:
        """Обработать одну job и вернуть ``False``, когда очередь пуста.

        ``KeyboardInterrupt`` намеренно не перехватывается: runtime-host вызовет
        ``abandon_current`` и вернёт lease/задачу в очередь.
        """
        try:
            item = self._current or self.jobs.claim_next()
        except RetryableDatabaseError:
            LOGGER.warning("Unable to claim ML job; retrying", exc_info=True)
            return False
        if item is None:
            return False
        self._current = item
        with frame_context(item.frame_id):
            return self._process_item(item)

    def _process_item(self, item: MlWorkItem) -> bool:
        LOGGER.info("ML job claimed | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt)
        self.diagnostics.append("ml_job_claimed", {
            "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
            "camera_id": item.camera_id, "captured_at": item.captured_at, "attempt": item.attempt,
        })
        try:
            analysis, fall_detected = self._analysis(item)
            result = self.jobs.complete(item, analysis, fall_detected=fall_detected)
        except RetryableDatabaseError:
            LOGGER.warning("Database busy; retaining current ML result for retry | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt, exc_info=True)
            return False
        except Exception as error:
            self.diagnostics.append("ml_job_failed", {
                "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
                "attempt": item.attempt, "error": str(error),
            })
            LOGGER.exception("ML job failed | frame_id=%s | job_id=%s | attempt=%s | error=%s", item.frame_id, item.job_id, item.attempt, error)
            try:
                retry = self.jobs.fail(item, str(error))
            except RetryableDatabaseError:
                LOGGER.warning("Unable to update ML job; retrying | frame_id=%s | job_id=%s | attempt=%s", item.frame_id, item.job_id, item.attempt, exc_info=True)
                return False
            if not retry:
                self._results.pop(item.job_id, None)
            self._current = None
            return True
        self.diagnostics.append("ml_job_persisted", {
            "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
            "fall_detected": fall_detected, "event_id": result["event_id"], "command_id": result["command_id"],
        })
        LOGGER.info("ML job completed | job_id=%s | frame_id=%s | fall=%s | event_id=%s", item.job_id, item.frame_id, fall_detected, result["event_id"])
        self._current = None
        self._results.pop(item.job_id, None)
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
        LOGGER.warning("ML worker force stop | frame_id=%s | abandoning job_id=%s", item.frame_id, item.job_id, extra={"frame_id": item.frame_id})
        self.jobs.abandon(item)
        self._current = None

    def release(self) -> None:
        self.jobs.release()
