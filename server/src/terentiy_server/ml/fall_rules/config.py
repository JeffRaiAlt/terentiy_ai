"""Загрузка конфигурации набора правил падения."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FallRuleConfig:
    """Параметры голосования и отдельных правил из ``fall-rules.toml``."""

    minimum_candidate_votes: int
    minimum_confirmation_votes: int
    keypoint_span_initial_pixels: float
    keypoint_span_tracked_pixels: float
    body_axis_minimum_length_ratio: float
    aspect_enabled: bool
    aspect_minimum_ratio: float
    vertical_enabled: bool
    vertical_minimum_speed: float
    vertical_comparison_interval_seconds: float
    vertical_comparison_tolerance_seconds: float
    vertical_maximum_current_to_reference_scale_ratio: float
    orientation_enabled: bool
    orientation_window_seconds: float
    orientation_terminal_angle: float
    orientation_total_change: float
    orientation_maximum_backward: float
    angular_enabled: bool
    angular_terminal_angle: float
    angular_measurement_window_seconds: float
    angular_minimum_speed: float

    @classmethod
    def from_file(cls, path: Path) -> "FallRuleConfig":
        if not path.is_file():
            raise ValueError(f"Fall rule configuration does not exist: {path}")
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        voting, aspect = data.get("voting", {}), data.get("aspect_ratio", {})
        pose_quality = data.get("pose_quality", {})
        keypoint_span = pose_quality.get("keypoint_span", {})
        body_axis = pose_quality.get("body_axis", {})
        vertical, orientation, angular = data.get("vertical_speed", {}), data.get("body_orientation", {}), data.get("angular_velocity", {})
        result = cls(
            minimum_candidate_votes=int(voting.get("minimum_candidate_votes", 1)), minimum_confirmation_votes=int(voting.get("minimum_confirmation_votes", 1)),
            keypoint_span_initial_pixels=float(keypoint_span.get("minimum_initial_pixels", 8)),
            keypoint_span_tracked_pixels=float(keypoint_span.get("minimum_tracked_pixels", 4)),
            body_axis_minimum_length_ratio=float(body_axis.get("minimum_length_bbox_height_ratio", 0.15)),
            aspect_enabled=bool(aspect.get("enabled", True)), aspect_minimum_ratio=float(aspect.get("minimum_ratio", 1.2)),
            vertical_enabled=bool(vertical.get("enabled", True)), vertical_minimum_speed=float(vertical.get("minimum_downward_body_axis_lengths_per_second", 1)),
            vertical_comparison_interval_seconds=float(vertical.get("comparison_interval_seconds", 0.5)),
            vertical_comparison_tolerance_seconds=float(vertical.get("comparison_tolerance_seconds", 0.15)),
            vertical_maximum_current_to_reference_scale_ratio=float(vertical.get("maximum_current_to_reference_scale_ratio", 2)),
            orientation_enabled=bool(orientation.get("enabled", True)), orientation_window_seconds=float(orientation.get("window_seconds", 1.5)),
            orientation_terminal_angle=float(orientation.get("minimum_terminal_angle_degrees", 55)), orientation_total_change=float(orientation.get("minimum_total_change_degrees", 25)), orientation_maximum_backward=float(orientation.get("maximum_backward_delta_degrees", 8)),
            angular_enabled=bool(angular.get("enabled", True)), angular_terminal_angle=float(angular.get("minimum_terminal_angle_degrees", 55)), angular_measurement_window_seconds=float(angular.get("measurement_window_seconds", 1)), angular_minimum_speed=float(angular.get("minimum_angular_speed_degrees_per_second", 60)),
        )
        if result.minimum_candidate_votes <= 0 or result.minimum_confirmation_votes <= 0:
            raise ValueError("Fall vote thresholds must be positive")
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
        return result
