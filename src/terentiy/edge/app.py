from __future__ import annotations

import argparse
import logging
from pathlib import Path

from terentiy.common.config import AgentConfig, LoggingConfig
from terentiy.common.logging import configure_logging
from terentiy.edge.agent import EdgeAgent, ImagePipeline
from terentiy.edge.backend import BackendClient
from terentiy.edge.camera import OpenCvRtspCamera
from terentiy.edge.media import JpegEncoder, MlDiagnosticImageWriter, MotionDiagnosticImageWriter
from terentiy.edge.ml import ModelMlAdapter
from terentiy.edge.motion import MotionDetector
from terentiy.edge.state import AgentStateStore
from terentiy.ml.model import UltralyticsYoloPersonDetectionModel
from terentiy.motion.model import OpenCvFrameDifferenceMotionModel


def run(config_path: str | Path = "config/agent.toml") -> None:
    """Run the edge agent with an explicit config path."""
    configure_logging("AGENT", LoggingConfig.from_file(config_path).level)
    config = AgentConfig.from_file(config_path)
    logger = logging.getLogger(__name__)
    logger.info(
        "Agent starting | name=%s | camera=%s | backend=%s | publish_every=%ss",
        config.agent_name, config.camera_id, config.server_url,
        config.image_publish_interval_seconds,
    )
    logger.info(
        "ML configuration | weights=%s | device=%s | image_size=%s | conf=%.2f | iou=%.2f",
        config.ml.weights, config.ml.device, config.ml.image_size,
        config.ml.confidence_threshold, config.ml.iou_threshold,
    )
    logger.info("ML diagnostic images | directory=%s", config.ml.diagnostic_image_directory)
    logger.info(
        "Motion configuration | sample_every=%ss | width=%s | pixel_threshold=%s | min_area_ratio=%.4f",
        config.motion.sample_interval_seconds, config.motion.processing_width,
        config.motion.pixel_threshold, config.motion.min_area_ratio,
    )
    model = UltralyticsYoloPersonDetectionModel(
        weights=config.ml.weights,
        confidence_threshold=config.ml.confidence_threshold,
        iou_threshold=config.ml.iou_threshold,
        image_size=config.ml.image_size,
        device=config.ml.device,
    )
    agent = EdgeAgent(
        config, BackendClient(config.server_url), OpenCvRtspCamera(config.camera),
        AgentStateStore(config.state_path),
        ImagePipeline(
            ml=ModelMlAdapter(model),
            encoder=JpegEncoder(),
            diagnostic_writer=MlDiagnosticImageWriter(config.ml.diagnostic_image_directory),
            motion_detector=MotionDetector(OpenCvFrameDifferenceMotionModel(config.motion)),
            motion_diagnostic_writer=MotionDiagnosticImageWriter(
                config.ml.diagnostic_image_directory
            ),
        ),
    )
    try:
        agent.run()
    except KeyboardInterrupt:
        logger.info("Agent stop requested")


def main() -> None:
    """Разобрать аргументы консольной точки входа и запустить агента."""
    parser = argparse.ArgumentParser(description="Terentiy edge agent")
    parser.add_argument("--config", default="config/agent.toml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
