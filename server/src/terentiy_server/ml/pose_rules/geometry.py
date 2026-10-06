"""Общая геометрия keypoints для правил положения и падения."""

from __future__ import annotations

import math
import statistics

from terentiy_server.ml.rule_interfaces import PoseObservation


def body_angle(
    observation: PoseObservation, confidence_threshold: float,
    minimum_length_bbox_height_ratio: float = 0.15,
) -> float | None:
    """Вернуть устойчивый угол оси плечо→бедро к вертикали в диапазоне 0..90°.

    Используются только одноимённые стороны тела. Короткие пары отсеиваются
    относительно высоты bbox, чтобы их angle не вносил шум в правила движения.
    """
    points = {point.name: point for point in observation.keypoints if point.confidence >= confidence_threshold}
    _, top, _, bottom = observation.bbox_xyxy
    minimum_length = abs(bottom - top) * minimum_length_bbox_height_ratio
    vectors = [
        (points[f"{side}_hip"].x - points[f"{side}_shoulder"].x,
         points[f"{side}_hip"].y - points[f"{side}_shoulder"].y)
        for side in ("left", "right")
        if f"{side}_shoulder" in points and f"{side}_hip" in points
        if math.hypot(
            points[f"{side}_hip"].x - points[f"{side}_shoulder"].x,
            points[f"{side}_hip"].y - points[f"{side}_shoulder"].y,
        ) >= minimum_length
    ]
    if not vectors:
        return None
    dx = sum(vector[0] for vector in vectors) / len(vectors)
    dy = sum(vector[1] for vector in vectors) / len(vectors)
    angle = abs(math.degrees(math.atan2(dx, dy)))
    return min(angle, 180 - angle)


def body_axis_length(
    observation: PoseObservation, confidence_threshold: float,
    minimum_length_bbox_height_ratio: float = 0.15,
) -> float | None:
    """Вернуть устойчивую длину одноимённых пар shoulder→hip в пикселях."""
    points = {point.name: point for point in observation.keypoints if point.confidence >= confidence_threshold}
    _, top, _, bottom = observation.bbox_xyxy
    minimum_length = abs(bottom - top) * minimum_length_bbox_height_ratio
    lengths = [
        math.hypot(
            points[f"{side}_hip"].x - points[f"{side}_shoulder"].x,
            points[f"{side}_hip"].y - points[f"{side}_shoulder"].y,
        )
        for side in ("left", "right")
        if f"{side}_shoulder" in points and f"{side}_hip" in points
        if math.hypot(
            points[f"{side}_hip"].x - points[f"{side}_shoulder"].x,
            points[f"{side}_hip"].y - points[f"{side}_shoulder"].y,
        ) >= minimum_length
    ]
    return statistics.median(lengths) if lengths else None
