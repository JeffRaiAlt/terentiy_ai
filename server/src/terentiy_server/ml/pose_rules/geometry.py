"""Общая геометрия keypoints для правил положения и падения."""

from __future__ import annotations

import math

from terentiy_server.ml.rule_interfaces import PoseObservation


def body_angle(observation: PoseObservation, confidence_threshold: float) -> float | None:
    """Вернуть угол оси плечи→бёдра к вертикали в градусах (0..90)."""
    points = {point.name: point for point in observation.keypoints if point.confidence >= confidence_threshold}
    shoulders = [points[name] for name in ("left_shoulder", "right_shoulder") if name in points]
    hips = [points[name] for name in ("left_hip", "right_hip") if name in points]
    if not shoulders or not hips:
        return None
    shoulder_x = sum(point.x for point in shoulders) / len(shoulders)
    shoulder_y = sum(point.y for point in shoulders) / len(shoulders)
    hip_x = sum(point.x for point in hips) / len(hips)
    hip_y = sum(point.y for point in hips) / len(hips)
    return abs(math.degrees(math.atan2(hip_x - shoulder_x, hip_y - shoulder_y)))
