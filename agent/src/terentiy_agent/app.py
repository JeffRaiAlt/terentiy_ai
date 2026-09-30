"""Console entry point for the independent Terentiy edge agent."""

from __future__ import annotations

import argparse

from terentiy_agent.camera import RtspCameraSource, VideoDirectoryCameraSource
from terentiy_agent.config import AgentSettings
from terentiy_agent.http import BackendClient
from terentiy_agent.logging_setup import configure_logging
from terentiy_agent.media import FrameOutbox, JpegEncoder
from terentiy_agent.runtime import EdgeAgent
from terentiy_agent.state import AgentIdentityStore, PendingClipCommandStore
from terentiy_agent.video_buffer import SegmentedVideoBuffer


def build_agent(config_path: str) -> EdgeAgent:
    """Build the runtime from only files within the agent project."""
    settings = AgentSettings.from_file(config_path)
    configure_logging(
        settings.logging.level,
        console=settings.logging.console,
        file_path=settings.logging.file_path,
        max_bytes=settings.logging.max_bytes,
        backup_count=settings.logging.backup_count,
    )
    return EdgeAgent(
        settings=settings,
        backend=BackendClient(settings.server.base_url, settings.server.request_timeout_seconds),
        camera=(
            VideoDirectoryCameraSource(settings.virtual_camera)
            if settings.camera.source == "virtual"
            else RtspCameraSource(settings.camera)
        ),
        encoder=JpegEncoder(
            settings.frames.jpeg_quality, settings.frames.max_width, settings.frames.max_height
        ),
        frame_outbox=FrameOutbox(
            settings.frames.spool_directory,
            settings.frames.max_pending_frames,
            settings.frames.max_spool_size_mb,
        ),
        video_buffer=SegmentedVideoBuffer(settings.video_buffer),
        identity_store=AgentIdentityStore(settings.state.identity_path),
        command_store=PendingClipCommandStore(settings.state.pending_commands_path),
    )


def run(config_path: str = "config/agent.toml") -> None:
    """Run the agent until Ctrl+C."""
    agent = build_agent(config_path)
    try:
        agent.run()
    except KeyboardInterrupt:
        # ``run`` owns the terminal interaction; the runtime's finally block closes the camera.
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Terentiy edge camera agent")
    parser.add_argument("--config", default="config/agent.toml")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
