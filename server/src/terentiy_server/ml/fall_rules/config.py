"""Загрузка конфигурации набора правил падения."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FallRuleConfig:
    """Пороговые суммы, веса (от 0 до 1) и параметры правил из ``fall-rules.toml``."""

    minimum_candidate_score: float
    minimum_confirmation_score: float
    candidate_timeout_seconds: float
    keypoint_span_initial_pixels: float
    keypoint_span_tracked_pixels: float
    body_axis_minimum_length_ratio: float
    aspect_enabled: bool
    aspect_minimum_ratio: float
    aspect_weight: float
    vertical_enabled: bool
    vertical_minimum_speed: float
    vertical_comparison_interval_seconds: float
    vertical_comparison_tolerance_seconds: float
    vertical_maximum_current_to_reference_scale_ratio: float
    vertical_weight: float
    orientation_enabled: bool
    orientation_window_seconds: float
    orientation_terminal_angle: float
    orientation_total_change: float
    orientation_maximum_backward: float
    orientation_weight: float
    angular_enabled: bool
    angular_terminal_angle: float
    angular_measurement_window_seconds: float
    angular_minimum_speed: float
    angular_weight: float
    confirmation_hip_drop_body_heights: float
    confirmation_minimum_duration_seconds: float
    confirmation_max_missing_observation_seconds: float
    confirmation_max_failed_confirmation_gap_seconds: float
    lower_body_enabled: bool
    lower_body_maximum_below_upper_body_baseline_heights: float
    lower_body_weight: float
    terminal_body_angle_weight: float
    hip_below_baseline_weight: float
    head_at_hip_weight: float
    track_disappearance_weight: float
    depthwise_enabled: bool = False

    @classmethod
    def from_file(cls, path: Path) -> "FallRuleConfig":
        if not path.is_file():
            raise ValueError(f"Fall rule configuration does not exist: {path}")
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        scoring, state, aspect = data.get("scoring", {}), data.get("state", {}), data.get("aspect_ratio", {})
        pose_quality = data.get("pose_quality", {})
        keypoint_span = pose_quality.get("keypoint_span", {})
        body_axis = pose_quality.get("body_axis", {})
        vertical, orientation, angular, confirmation = data.get("vertical_speed", {}), data.get("body_orientation", {}), data.get("angular_velocity", {}), data.get("confirmation", {})
        lower_body = confirmation.get("lower_body_at_upper_body_level", {})
        result = cls(
            minimum_candidate_score=float(scoring.get("minimum_candidate_score", 1.0)),
            minimum_confirmation_score=float(scoring.get("minimum_confirmation_score", 1.0)),
            candidate_timeout_seconds=float(state.get("candidate_timeout_seconds", 3.0)),
            keypoint_span_initial_pixels=float(keypoint_span.get("minimum_initial_pixels", 8)),
            keypoint_span_tracked_pixels=float(keypoint_span.get("minimum_tracked_pixels", 4)),
            body_axis_minimum_length_ratio=float(body_axis.get("minimum_length_bbox_height_ratio", 0.15)),
            aspect_enabled=bool(aspect.get("enabled", True)), aspect_minimum_ratio=float(aspect.get("minimum_ratio", 1.2)),
            aspect_weight=float(aspect.get("weight", 1.0)),
            vertical_enabled=bool(vertical.get("enabled", True)), vertical_minimum_speed=float(vertical.get("minimum_downward_body_axis_lengths_per_second", 1)),
            vertical_comparison_interval_seconds=float(vertical.get("comparison_interval_seconds", 0.5)),
            vertical_comparison_tolerance_seconds=float(vertical.get("comparison_tolerance_seconds", 0.15)),
            vertical_maximum_current_to_reference_scale_ratio=float(vertical.get("maximum_current_to_reference_scale_ratio", 2)),
            vertical_weight=float(vertical.get("weight", 1.0)),
            orientation_enabled=bool(orientation.get("enabled", True)), orientation_window_seconds=float(orientation.get("window_seconds", 1.5)),
            orientation_terminal_angle=float(orientation.get("minimum_terminal_angle_degrees", 55)), orientation_total_change=float(orientation.get("minimum_total_change_degrees", 25)), orientation_maximum_backward=float(orientation.get("maximum_backward_delta_degrees", 8)),
            orientation_weight=float(orientation.get("weight", 1.0)),
            angular_enabled=bool(angular.get("enabled", True)), angular_terminal_angle=float(angular.get("minimum_terminal_angle_degrees", 55)), angular_measurement_window_seconds=float(angular.get("measurement_window_seconds", 1)), angular_minimum_speed=float(angular.get("minimum_angular_speed_degrees_per_second", 60)),
            angular_weight=float(angular.get("weight", 1.0)),
            confirmation_hip_drop_body_heights=float(confirmation.get("minimum_hip_drop_body_heights", 0.20)),
            confirmation_minimum_duration_seconds=float(confirmation.get("minimum_duration_seconds", 0.5)),
            confirmation_max_missing_observation_seconds=float(confirmation.get("maximum_missing_observation_seconds", 0.3)),
            confirmation_max_failed_confirmation_gap_seconds=float(confirmation.get("maximum_failed_confirmation_gap_seconds", 0.0)),
            lower_body_enabled=bool(lower_body.get("enabled", True)),
            lower_body_maximum_below_upper_body_baseline_heights=float(lower_body.get("maximum_below_upper_body_baseline_heights", 0.2)),
            lower_body_weight=float(lower_body.get("weight", 1.0)),
            terminal_body_angle_weight=float(confirmation.get("terminal_body_angle_weight", 1.0)),
            hip_below_baseline_weight=float(confirmation.get("hip_below_baseline_weight", 1.0)),
            head_at_hip_weight=float(confirmation.get("head_at_hip_weight", 1.0)),
            track_disappearance_weight=float(confirmation.get("track_disappearance_weight", 1.0)),
            depthwise_enabled=bool(data.get("depthwise_fall", {}).get("enabled", False)),
        )
        if result.minimum_candidate_score <= 0 or result.minimum_confirmation_score <= 0:
            raise ValueError("Fall score thresholds must be positive")
        weights = (
            result.aspect_weight, result.vertical_weight, result.orientation_weight,
            result.angular_weight, result.terminal_body_angle_weight,
            result.hip_below_baseline_weight, result.head_at_hip_weight,
            result.lower_body_weight, result.track_disappearance_weight,
        )
        if any(not 0 <= weight <= 1 for weight in weights):
            raise ValueError("Fall rule weights must be between 0 and 1")
        if result.candidate_timeout_seconds <= 0:
            raise ValueError("state.candidate_timeout_seconds must be positive")
        if result.keypoint_span_initial_pixels <= 0 or result.keypoint_span_tracked_pixels <= 0:
            raise ValueError("pose_quality.keypoint_span thresholds must be positive")
        if result.keypoint_span_tracked_pixels > result.keypoint_span_initial_pixels:
            raise ValueError("pose_quality.keypoint_span.minimum_tracked_pixels must not exceed minimum_initial_pixels")
        if not 0 < result.body_axis_minimum_length_ratio <= 1:
            raise ValueError("pose_quality.body_axis.minimum_length_bbox_height_ratio must be in (0, 1]")
        if result.vertical_comparison_interval_seconds <= 0:
            raise ValueError("vertical_speed.comparison_interval_seconds must be positive")
        if result.vertical_comparison_tolerance_seconds < 0:
            raise ValueError("vertical_speed.comparison_tolerance_seconds must be non-negative")
        if result.vertical_minimum_speed <= 0:
            raise ValueError("vertical_speed.minimum_downward_body_axis_lengths_per_second must be positive")
        if result.vertical_maximum_current_to_reference_scale_ratio < 1:
            raise ValueError("vertical_speed.maximum_current_to_reference_scale_ratio must be at least 1")
        if result.orientation_window_seconds <= 0:
            raise ValueError("body_orientation.window_seconds must be positive")
        if result.angular_measurement_window_seconds <= 0:
            raise ValueError("angular_velocity.measurement_window_seconds must be positive")
        if result.confirmation_hip_drop_body_heights < 0:
            raise ValueError("confirmation.minimum_hip_drop_body_heights must be non-negative")
        if result.confirmation_minimum_duration_seconds < 0:
            raise ValueError("confirmation.minimum_duration_seconds must not be negative")
        if result.confirmation_max_missing_observation_seconds < 0:
            raise ValueError("confirmation.maximum_missing_observation_seconds must not be negative")
        if result.confirmation_max_failed_confirmation_gap_seconds < 0:
            raise ValueError("confirmation.maximum_failed_confirmation_gap_seconds must not be negative")
        if result.lower_body_maximum_below_upper_body_baseline_heights < 0:
            raise ValueError("confirmation.lower_body_at_upper_body_level.maximum_below_upper_body_baseline_heights must not be negative")
        return result
