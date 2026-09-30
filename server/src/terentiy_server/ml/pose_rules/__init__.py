"""Независимые правила определения положения тела."""

from .aspect_ratio import AspectRatioPositionRule
from .body_orientation import BodyOrientationPositionRule
from .quality import filter_keypoint_confidence, has_minimum_keypoint_span

__all__ = ["AspectRatioPositionRule", "BodyOrientationPositionRule", "filter_keypoint_confidence", "has_minimum_keypoint_span"]
