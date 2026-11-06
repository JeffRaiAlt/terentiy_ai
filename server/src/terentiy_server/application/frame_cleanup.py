"""Bounded cleanup of ordinary terminal frames; alarm history is retained."""
import logging
from datetime import timedelta

from terentiy_server.application.common import utc_now
from terentiy_server.application.service_interfaces import MediaService
from terentiy_server.application.unit_of_work import UnitOfWorkFactory
from terentiy_server.config.settings import FrameCleanupConfig

LOGGER = logging.getLogger(__name__)


class FrameCleanupService:
    def __init__(self, uows: UnitOfWorkFactory, storage: MediaService, config: FrameCleanupConfig) -> None:
        self.uows, self.storage, self.config = uows, storage, config

    def tick(self) -> None:
        with self.uows() as uow:
            cameras = uow.monitoring.cameras()
        for camera in cameras:
            try:
                with self.uows() as uow:
                    if not uow.monitoring.try_lock_camera(camera.id):
                        continue
                    cutoff = utc_now() - timedelta(seconds=self.config.retention_seconds)
                    uow.cleanup.remove_ordinary_frames(camera.id, camera.camera_id, cutoff, self.config.batch_size)
                self._remove_files(camera.id)
            except Exception:
                LOGGER.exception("Frame cleanup failed; retrying next pass | agent_id=%s", camera.id)

    def _remove_files(self, agent_id: str) -> None:
        with self.uows() as uow:
            media = uow.cleanup.orphan_frame_media(agent_id, self.config.batch_size)
        for item in media:
            frame_id = item.metadata.get("frame_id", "-")
            try:
                # The frame deletion is already committed. A failure here leaves
                # orphan metadata for retry, never a live frame without its file.
                self.storage.delete(item.storage_key)
                with self.uows() as uow:
                    uow.cleanup.remove_orphan_media(item.id)
                LOGGER.info("Frame media removed | frame_id=%s | media_id=%s", frame_id, item.id, extra={"frame_id": frame_id})
            except Exception:
                LOGGER.exception("Unable to remove orphan frame media | frame_id=%s | media_id=%s", frame_id, item.id, extra={"frame_id": frame_id})
