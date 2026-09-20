"""Последовательные локальные правила первичной детекции падения."""

from .aspect_ratio import BoundingBoxAspectRatioRule, FallRuleMatch
from .vertical_speed import HipCenterVerticalSpeedRule
from .body_orientation import BodyOrientationAngleRule
from .angular_velocity import BodyAngularVelocityRule
from .contracts import FallCandidateRule, FallConfirmationRule

__all__ = [
    "BodyAngularVelocityRule", "BodyOrientationAngleRule", "BoundingBoxAspectRatioRule",
    "FallCandidateRule", "FallConfirmationRule", "FallRuleMatch", "HipCenterVerticalSpeedRule",
]
