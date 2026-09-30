"""Отдельный долгоживущий worker для очередных ML-задач.

Worker не принимает HTTP-запросы. Он получает уже сохранённый кадр через
``MlJobQueue``, анализирует его локальным ``ServerFrameAnalyzer`` и в отдельной
транзакции фиксирует JSON/событие/команду клипа.
"""

from __future__ import annotations

import argparse
import logging
import signal
from threading import Event
from pathlib import Path
from uuid import uuid4

from terentiy_server.app import build_worker_components
from terentiy_server.config.settings import config_path_from_environment
from terentiy_server.diagnostics.sink import JsonlMlDiagnosticSink
from terentiy_server.diagnostics.images import MlDebugImageWriter
from terentiy_server.ml.analyzer import ServerFrameAnalyzer


LOGGER = logging.getLogger(__name__)


def _install_shutdown_handlers(stop_requested: Event) -> callable:
    """Установить двухфазную остановку и вернуть функцию восстановления handlers.

    Первый SIGINT/SIGTERM переводит worker в drain: новые jobs не claim-ятся,
    текущая завершается. Второй сигнал вызывает ``KeyboardInterrupt``: текущая
    job возвращается в очередь через ``abandon`` и lease освобождается.
    """
    previous: dict[int, signal.Handlers] = {}

    def request_stop(signum: int, _frame: object) -> None:
        if stop_requested.is_set():
            raise KeyboardInterrupt
        LOGGER.info("ML worker drain requested | signal=%s", signal.Signals(signum).name)
        stop_requested.set()

    for value in (signal.SIGINT, signal.SIGTERM):
        previous[value] = signal.signal(value, request_stop)

    def restore() -> None:
        for value, handler in previous.items():
            signal.signal(value, handler)

    return restore


def run(config_path: str | Path | None = None) -> None:
    """Запустить polling-цикл одного worker до штатной или принудительной остановки.

    На каждую job последовательность фиксирована: claim -> read JPEG -> analyze
    -> complete. Любая ошибка пишется в JSONL/текстовый лог и передаётся ``fail``;
    queue либо вернёт задачу в queued, либо сделает failed после max attempts.
    """
    worker_id = str(uuid4())
    settings, engine, jobs = build_worker_components(config_path or config_path_from_environment(), worker_id)
    diagnostics = JsonlMlDiagnosticSink(settings.diagnostics.ml_jsonl_directory, worker_id)
    # Модели создаются один раз, а не для каждого кадра: это сохраняет память GPU
    # и in-memory историю pose track-ов агента.
    debug_images = MlDebugImageWriter(
        settings.diagnostics.debug_images_directory,
        settings.diagnostics.debug_images_enabled,
    )
    analyzer = ServerFrameAnalyzer(settings.ml, diagnostics, debug_images)
    diagnostics.append("worker_started", {
        "person_provider": settings.ml.person.provider,
        "pose_provider": settings.ml.pose.provider,
        "person_model": settings.ml.person.weights.name,
        "pose_model": settings.ml.pose.weights.name,
        "debug_images_enabled": settings.diagnostics.debug_images_enabled,
        "debug_images_directory": str(settings.diagnostics.debug_images_directory),
    })
    # This record is deliberately emitted only after ``ServerFrameAnalyzer``
    # has loaded both providers.  It is therefore an operator-visible
    # confirmation of the actual models and inference settings in use, not
    # merely the requested TOML values.
    startup_settings = (
        ("worker_id", worker_id),
        ("ml.device", settings.ml.device),
        ("ml.person.provider", settings.ml.person.provider.value),
        ("ml.person.weights", settings.ml.person.weights),
        ("ml.person.confidence_threshold", settings.ml.person.confidence_threshold),
        ("ml.person.iou_threshold", settings.ml.person.iou_threshold),
        ("ml.person.image_size", settings.ml.person.image_size),
        ("ml.pose.provider", settings.ml.pose.provider.value),
        ("ml.pose.weights", settings.ml.pose.weights),
        ("ml.pose.confidence_threshold", settings.ml.pose.confidence_threshold),
        ("ml.pose.keypoint_confidence_threshold", settings.ml.pose.keypoint_confidence_threshold),
        ("ml.pose.iou_threshold", settings.ml.pose.iou_threshold),
        ("ml.pose.image_size", settings.ml.pose.image_size),
        ("ml.rules_path", settings.ml.rules_path),
        ("ml.tracking_history_seconds", settings.ml.tracking_history_seconds),
        ("ml.tracking_iou_threshold", settings.ml.tracking_iou_threshold),
        ("ml.fall_cooldown_seconds", settings.ml.fall_cooldown_seconds),
        ("worker.poll_interval_seconds", settings.worker.poll_interval_seconds),
        ("worker.max_attempts", settings.worker.max_attempts),
        ("worker.stale_job_after_seconds", settings.worker.stale_job_after_seconds),
    )
    LOGGER.info("ML providers initialized")
    for name, value in startup_settings:
        LOGGER.info("startup setting | %s=%s", name, value)
    stop_requested = Event()
    restore_handlers = _install_shutdown_handlers(stop_requested)
    current_item = None
    try:
        while not stop_requested.is_set():
            item = jobs.claim_next()
            if item is None:
                # Event.wait вместо sleep позволяет первому SIGTERM немедленно
                # разбудить polling и не ждать полного poll_interval.
                stop_requested.wait(settings.worker.poll_interval_seconds)
                continue
            current_item = item
            diagnostics.append("ml_job_claimed", {
                "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
                "camera_id": item.camera_id, "captured_at": item.captured_at, "attempt": item.attempt,
            })
            try:
                # Queue отделяет чтение immutable media от изменения job status;
                # analyzer ничего не знает о SQLAlchemy и может быть протестирован
                # как чистый ML-компонент.
                content = jobs.read_media(item)
                analysis, fall_detected = analyzer.analyze(item, content)
                result = jobs.complete(item, analysis, fall_detected=fall_detected)
                diagnostics.append("ml_job_persisted", {
                    "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
                    "fall_detected": fall_detected, "event_id": result["event_id"], "command_id": result["command_id"],
                })
                LOGGER.info(
                    "ML job completed | job_id=%s | frame_id=%s | fall=%s | event_id=%s",
                    item.job_id,
                    item.frame_id,
                    fall_detected,
                    result["event_id"],
                )
            except Exception as error:
                diagnostics.append("ml_job_failed", {
                    "job_id": item.job_id, "frame_id": item.frame_id, "agent_id": item.agent_id,
                    "attempt": item.attempt, "error": str(error),
                })
                LOGGER.exception("ML job failed | job_id=%s | error=%s", item.job_id, error)
                jobs.fail(item, str(error))
            finally:
                current_item = None
    except KeyboardInterrupt:
        if current_item is not None:
            diagnostics.append("ml_job_abandoned", {
                "job_id": current_item.job_id, "frame_id": current_item.frame_id,
                "agent_id": current_item.agent_id, "attempt": current_item.attempt,
            })
            LOGGER.warning("ML worker force stop | abandoning job_id=%s", current_item.job_id)
            jobs.abandon(current_item)
    finally:
        # ``release`` снимает все lease данного worker, включая агента без
        # текущей job. После этого другой живой worker может продолжить поток.
        diagnostics.append("worker_stopped", {"drain_requested": stop_requested.is_set()})
        jobs.release()
        engine.dispose()
        restore_handlers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Terentiy server ML worker")
    parser.add_argument("--config", type=Path, default=config_path_from_environment())
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
