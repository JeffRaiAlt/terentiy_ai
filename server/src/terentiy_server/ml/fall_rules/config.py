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
    aspect_enabled: bool
    aspect_minimum_ratio: float
    vertical_enabled: bool
    vertical_minimum_speed: float
    vertical_comparison_interval_seconds: float
    vertical_comparison_tolerance_seconds: float
    orientation_enabled: bool
    orientation_window: int
    orientation_terminal_angle: float
    orientation_total_change: float
    orientation_maximum_backward: float
    angular_enabled: bool
    angular_terminal_angle: float
    angular_minimum_speed: float

    @classmethod
    def from_file(cls, path: Path) -> "FallRuleConfig":
        if not path.is_file():
            raise ValueError(f"Fall rule configuration does not exist: {path}")
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        voting, aspect = data.get("voting", {}), data.get("aspect_ratio", {})
        vertical, orientation, angular = data.get("vertical_speed", {}), data.get("body_orientation", {}), data.get("angular_velocity", {})
        result = cls(
            minimum_candidate_votes=int(voting.get("minimum_candidate_votes", 1)), minimum_confirmation_votes=int(voting.get("minimum_confirmation_votes", 1)),
            aspect_enabled=bool(aspect.get("enabled", True)), aspect_minimum_ratio=float(aspect.get("minimum_ratio", 1.2)),
            vertical_enabled=bool(vertical.get("enabled", True)), vertical_minimum_speed=float(vertical.get("minimum_downward_pixels_per_second", 100)),
            vertical_comparison_interval_seconds=float(vertical.get("comparison_interval_seconds", 0.5)),
            vertical_comparison_tolerance_seconds=float(vertical.get("comparison_tolerance_seconds", 0.15)),
            orientation_enabled=bool(orientation.get("enabled", True)), orientation_window=int(orientation.get("window_observations", 4)),
            orientation_terminal_angle=float(orientation.get("minimum_terminal_angle_degrees", 55)), orientation_total_change=float(orientation.get("minimum_total_change_degrees", 25)), orientation_maximum_backward=float(orientation.get("maximum_backward_delta_degrees", 8)),
            angular_enabled=bool(angular.get("enabled", True)), angular_terminal_angle=float(angular.get("minimum_terminal_angle_degrees", 55)), angular_minimum_speed=float(angular.get("minimum_angular_speed_degrees_per_second", 60)),
        )
        if result.minimum_candidate_votes <= 0 or result.minimum_confirmation_votes <= 0:
            raise ValueError("Fall vote thresholds must be positive")
        if result.vertical_comparison_interval_seconds <= 0:
            raise ValueError("vertical_speed.comparison_interval_seconds must be positive")
        if result.vertical_comparison_tolerance_seconds < 0:
            raise ValueError("vertical_speed.comparison_tolerance_seconds must be non-negative")
        return result
