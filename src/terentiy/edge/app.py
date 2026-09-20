from __future__ import annotations

import argparse
import logging
from pathlib import Path

from terentiy.common.config import AgentConfig, LoggingConfig
from terentiy.common.logging import configure_logging
from terentiy.edge.agent import EdgeAgent, ImagePipeline
from terentiy.edge.backend import BackendClient
from terentiy.edge.frame_source_factory import create_frame_source
from terentiy.edge.media import (
    JpegEncoder, MlDiagnosticImageWriter, MotionDiagnosticImageWriter,
    PoseDiagnosticImageWriter,
)
from terentiy.edge.ml import ModelMlAdapter
from terentiy.edge.motion import MotionDetector
from terentiy.edge.pose import ModelPoseAdapter, TopDownPoseAdapter
from terentiy.edge.pose_factory import PoseModelFactory
from terentiy.edge.person_factory import create_person_detector
from terentiy.edge.state import AgentStateStore
from terentiy.edge.tracking import (
    InMemoryTrackObservationRepository,
    JsonlTrackingSink,
    LocalFallAnalyzer,
    PoseObservationFactory,
    PoseTrackingComponents,
)
from terentiy.motion.model import OpenCvFrameDifferenceMotionModel
from terentiy.pose_rules import KeypointConfidenceRule, MinimumKeypointSpanRule, PoseRuleEngine


def _log_model_configuration(logger: logging.Logger, config: AgentConfig) -> None:
    """Вывести отдельный читаемый блок, чтобы активные модели были видны в первых строках лога."""
    # Разделители намеренно одинаковы: их легко найти поиском среди логов долгого запуска.
    logger.info("#################### МОДЕЛИ ####################")
    # Обычный ML detector по-прежнему обслуживает публикацию кадров на backend.
    logger.info("PERSON ML      | Ultralytics YOLO | weights=%s | device=%s | size=%s | conf=%.2f | iou=%.2f",
                config.ml.weights, config.ml.device, config.ml.image_size,
                config.ml.confidence_threshold, config.ml.iou_threshold)
    # Pose provider отделён от PERSON ML: он запускается по своему расписанию.
    logger.info("POSE           | provider=%s | every=%ss | keypoint_conf=%.2f | min_span=%spx",
                config.pose.provider, config.pose.sample_interval_seconds,
                config.pose.keypoint_confidence_threshold, config.pose.min_keypoint_span_pixels)
    if config.pose.provider.strip().lower() == "onnx_rtmpose":
        # Две ONNX-модели показываем на отдельных строках, чтобы не путать detector и pose estimator.
        logger.info("POSE DETECTOR  | %s ONNX | weights=%s | person_conf=%.2f | input=%s",
                    config.pose.onnx_person_detector, config.pose.onnx_detector_weights,
                    config.pose.confidence_threshold, config.pose.image_size)
        logger.info("POSE KEYPOINTS | RTMPose ONNX | weights=%s | device=%s",
                    config.pose.onnx_pose_weights, config.pose.device)
    logger.info("##################################################")


def run(config_path: str | Path = "config/agent.toml") -> None:
    """Run the edge agent with an explicit config path."""
    logging_config = LoggingConfig.from_file(config_path)
    configure_logging(
        "AGENT", logging_config.level, console=logging_config.console,
        file_path=logging_config.file_path, max_bytes=logging_config.max_bytes,
        backup_count=logging_config.backup_count,
    )
    config = AgentConfig.from_file(config_path)
    logger = logging.getLogger(__name__)
    logger.info(
        "Agent starting | name=%s | camera=%s | source=%s | backend=%s | publish_every=%ss",
        config.agent_name, config.camera_id, config.frame_source.type,
        config.server_url, config.image_publish_interval_seconds,
    )
    _log_model_configuration(logger, config)
    logger.info("ML diagnostic images | directory=%s", config.ml.diagnostic_image_directory)
    logger.info(
        "Pose configuration | provider=%s | weights=%s | every=%ss | person_conf=%.2f | keypoint_conf=%.2f | min_span=%spx | diagnostics=%s | directory=%s | max_images=%s",
        config.pose.provider, config.pose.weights, config.pose.sample_interval_seconds, config.pose.confidence_threshold,
        config.pose.keypoint_confidence_threshold,
        config.pose.min_keypoint_span_pixels, config.pose.diagnostic_enabled,
        config.pose.diagnostic_image_directory, config.pose.diagnostic_max_images,
    )
    logger.info(
        "Pose tracking | enabled=%s | tracker=%s | history_seconds=%s | observations=%s",
        config.pose.tracking_enabled, config.pose.tracking_tracker,
        config.pose.tracking_history_seconds, config.pose.tracking_observations_directory,
    )
    logger.info(
        "Motion configuration | sample_every=%ss | width=%s | pixel_threshold=%s | min_area_ratio=%.4f",
        config.motion.sample_interval_seconds, config.motion.processing_width,
        config.motion.pixel_threshold, config.motion.min_area_ratio,
    )
    model = create_person_detector(config.ml)
    person_adapter = ModelMlAdapter(model)
    # Фабрика подменяет только ML backend; person/motion и edge orchestration не меняются.
    pose_model = PoseModelFactory.create(config.pose)
    pose_tracking = None
    if config.pose.tracking_enabled:
        rules_path = Path(config_path).resolve().parent / "fall-rules.toml"
        repository = InMemoryTrackObservationRepository(config.pose.tracking_history_seconds)
        fall_analyzer = LocalFallAnalyzer(repository, rules_path)
        pose_tracking = PoseTrackingComponents(
            PoseObservationFactory(config.camera_id), repository, fall_analyzer,
            JsonlTrackingSink(config.pose.tracking_observations_directory),
        )
    agent = EdgeAgent(
        config, BackendClient(config.server_url), create_frame_source(config),
        AgentStateStore(config.state_path),
        ImagePipeline(
            ml=person_adapter,
            encoder=JpegEncoder(),
            diagnostic_writer=MlDiagnosticImageWriter(config.ml.diagnostic_image_directory),
            motion_detector=MotionDetector(OpenCvFrameDifferenceMotionModel(config.motion)),
            motion_diagnostic_writer=MotionDiagnosticImageWriter(
                config.ml.diagnostic_image_directory
            ),
            # Writer отсутствует при false, поэтому отключение не создаёт локальных JPEG.
            pose_diagnostic_writer=(
                PoseDiagnosticImageWriter(
                    config.pose.diagnostic_image_directory, config.pose.diagnostic_max_images
                )
                if config.pose.diagnostic_enabled else None
            ),
            pose=TopDownPoseAdapter(
                person_adapter,
                ModelPoseAdapter(
                    pose_model,
                    PoseRuleEngine((
                        KeypointConfidenceRule(config.pose.keypoint_confidence_threshold),
                        MinimumKeypointSpanRule(config.pose.min_keypoint_span_pixels),
                    )),
                ),
            ),
        ),
        pose_tracking=pose_tracking,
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
