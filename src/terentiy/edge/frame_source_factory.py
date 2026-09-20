from __future__ import annotations

from terentiy.common.config import AgentConfig
from terentiy.edge.camera import OpenCvRtspCamera
from terentiy.edge.frame_source import FrameSource
from terentiy.edge.video_source import OpenCvVideoDirectorySource


def create_frame_source(config: AgentConfig) -> FrameSource:
    """Создать единственную выбранную настройкой реализацию источника кадров."""
    if config.frame_source.type == "camera":
        return OpenCvRtspCamera(config.camera)
    if config.frame_source.type == "video_directory":
        return OpenCvVideoDirectorySource(config.video_directory)
    raise ValueError(f"Unsupported frame source type: {config.frame_source.type}")
