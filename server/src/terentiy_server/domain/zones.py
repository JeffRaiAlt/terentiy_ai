"""Чистые правила критических зон: геометрия и выбор опорной точки."""

from __future__ import annotations

import math
from typing import Any


class InvalidZone(ValueError):
    pass


def parse_polygon(value: object, *, minimum_area: float = 0.005) -> list[list[float]]:
    if not isinstance(value, list) or not 3 <= len(value) <= 12: raise InvalidZone("polygon must contain from 3 to 12 points")
    polygon: list[list[float]] = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2 or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in point): raise InvalidZone("every polygon point must be numeric [x, y]")
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= 1 or not 0 <= y <= 1: raise InvalidZone("polygon coordinates must be between 0 and 1")
        polygon.append([x, y])
    if len({(x, y) for x, y in polygon}) != len(polygon): raise InvalidZone("polygon points must be distinct")
    area = abs(sum(polygon[index][0] * polygon[(index + 1) % len(polygon)][1] - polygon[(index + 1) % len(polygon)][0] * polygon[index][1] for index in range(len(polygon)))) / 2
    if area < minimum_area:
        raise InvalidZone(f"polygon area must be at least {minimum_area * 100:g} percent of the frame")
    for first in range(len(polygon)):
        for second in range(first + 1, len(polygon)):
            if (first + 1) % len(polygon) in (second, (second + 1) % len(polygon)) or (second + 1) % len(polygon) == first: continue
            if _intersects(polygon[first], polygon[(first + 1) % len(polygon)], polygon[second], polygon[(second + 1) % len(polygon)]): raise InvalidZone("polygon must not self-intersect")
    return polygon


def contains(point: dict[str, float], polygon: list[list[float]]) -> bool:
    x, y, inside = point["x"], point["y"], False
    for index, current in enumerate(polygon):
        previous = polygon[index - 1]
        if abs(_orientation(previous, current, [x, y])) < 1e-9 and min(previous[0], current[0]) <= x <= max(previous[0], current[0]) and min(previous[1], current[1]) <= y <= max(previous[1], current[1]): return True
        if (current[1] > y) != (previous[1] > y) and x < (previous[0] - current[0]) * (y - current[1]) / (previous[1] - current[1]) + current[0]: inside = not inside
    return inside


def support_points(analysis: dict[str, Any], width: int, height: int) -> tuple[bool, list[tuple[dict[str, float], str]]]:
    people, poses = analysis.get("people", []), analysis.get("poses", [])
    result: list[tuple[dict[str, float], str]] = []
    for pose in poses if isinstance(poses, list) else []:
        if not isinstance(pose, dict): continue
        ankles = []
        for keypoint in pose.get("keypoints", []):
            if isinstance(keypoint, dict) and keypoint.get("name") in ("left_ankle", "right_ankle"):
                try:
                    if float(keypoint.get("confidence", 0)) > 0: ankles.append((float(keypoint["x"]), float(keypoint["y"])))
                except (KeyError, TypeError, ValueError): pass
        if len(ankles) == 2: result.append(({"x": (ankles[0][0] + ankles[1][0]) / (2 * width), "y": (ankles[0][1] + ankles[1][1]) / (2 * height)}, "full"))
        elif len(ankles) == 1: result.append(({"x": ankles[0][0] / width, "y": ankles[0][1] / height}, "degraded"))
    if not result and isinstance(people, list):
        for person in people:
            try:
                box = person["bbox_xyxy"]; result.append(({"x": (float(box[0]) + float(box[2])) / (2 * width), "y": float(box[3]) / height}, "degraded"))
            except (KeyError, TypeError, ValueError, IndexError): pass
    return bool(people) or bool(poses), [(point, quality) for point, quality in result if 0 <= point["x"] <= 1 and 0 <= point["y"] <= 1]


def _orientation(a: list[float], b: list[float], c: list[float]) -> float: return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
def _intersects(a: list[float], b: list[float], c: list[float], d: list[float]) -> bool:
    ac, ad, ca, cb = _orientation(a, b, c), _orientation(a, b, d), _orientation(c, d, a), _orientation(c, d, b)
    return (ac > 0) != (ad > 0) and (ca > 0) != (cb > 0)
