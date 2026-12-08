"""Causal, numeric summaries of model observations and rule traces."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import acos, atan2, degrees, hypot, isfinite
from statistics import fmean

from .labels import BBOX


def numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and isfinite(value)


def values(row: dict, names: tuple[str, ...], prefix: str) -> dict[str, float]:
    return {prefix + name: float(row[name]) for name in names if numeric(row.get(name))}


GEOMETRY = ("bbox_aspect", "bbox_center_x_norm", "bbox_center_y_norm", "hip_y_norm", "torso_angle_deg")
POSE_STATES = ("standing_like", "seated_like", "horizontal", "unknown")
OBS_QUALITY = (
    "person_confidence", "pose_confidence", "keypoint_count", "pose_present",
    "seconds_since_previous_track_pose", "bbox_fast_corner_density", "pose_crop_rotation_deg",
)
STATE_VALUES = (
    "candidate_score", "confirmation_score", "minimum_candidate_score", "minimum_confirmation_score",
    "confirmation_duration_seconds", "confirmation_required_duration_seconds",
    "confirmation_missing_gap_seconds", "candidate_active", "candidate_started_now", "candidate_was_pending",
)
FRAME_VALUES = (
    "brightness_mean", "contrast_p95_p05", "dark_pixel_ratio", "bright_pixel_ratio", "sharpness_laplacian_var",
)


def observation_features(row: dict, width: int, height: int, points: tuple[str, ...]) -> dict[str, float]:
    result = values(row, OBS_QUALITY, "observation__")
    result["observation__keypoint_missing_ratio"] = 1.0 - row["keypoint_count"] / len(points)
    box = tuple(row.get(k) for k in BBOX)
    if all(numeric(n) for n in box) and box[2] > box[0] and box[3] > box[1]:
        result.update({
            "bbox_aspect": (box[2] - box[0]) / (box[3] - box[1]),
            "bbox_width_norm": (box[2] - box[0]) / width,
            "bbox_height_norm": (box[3] - box[1]) / height,
            "bbox_center_x_norm": (box[0] + box[2]) / (2 * width),
            "bbox_center_y_norm": (box[1] + box[3]) / (2 * height),
            "bbox_bottom_margin_norm": 1 - box[3] / height,
        })
    confidence = []
    for name in points:
        for coord, scale in (("x", width), ("y", height), ("confidence", 1)):
            field = f"{name}_{coord}"
            if numeric(row.get(field)):
                result[f"keypoint__{field}"] = row[field] / scale
        if numeric(row.get(f"{name}_confidence")):
            confidence.append(row[f"{name}_confidence"])
    if confidence:
        result["observation__keypoint_confidence_mean"] = fmean(confidence)
        result["observation__keypoint_confidence_min"] = min(confidence)
    hips = point_center(row, ("left_hip", "right_hip"))
    shoulders = point_center(row, ("left_shoulder", "right_shoulder"))
    if hips:
        result["hip_y_norm"] = hips[1] / height
        result["hip_x_norm"] = hips[0] / width
    if shoulders:
        result["shoulder_y_norm"] = shoulders[1] / height
    if hips and shoulders and hips != shoulders:
        result["torso_angle_deg"] = degrees(atan2(abs(hips[0] - shoulders[0]), abs(hips[1] - shoulders[1])))
    if numeric(row.get("nose_y")):
        result["head_y_norm"] = row["nose_y"] / height
    knees = [angle for side in ("left", "right") if (angle := knee_angle(row, side)) is not None]
    if knees:
        result["knee_angle_deg"] = fmean(knees)
    angle = result.get("torso_angle_deg")
    state = "unknown"
    if angle is not None:
        if angle >= 55:
            state = "horizontal"
        elif angle <= 35 and knees:
            if fmean(knees) >= 155:
                state = "standing_like"
            elif fmean(knees) <= 120:
                state = "seated_like"
    result.update({f"pose_state__{name}": float(state == name) for name in POSE_STATES})
    return result


def knee_angle(row: dict, side: str) -> float | None:
    points = [point_center(row, (f"{side}_{joint}",)) for joint in ("hip", "knee", "ankle")]
    if any(point is None for point in points):
        return None
    hip, knee, ankle = points
    first = (hip[0] - knee[0], hip[1] - knee[1])
    second = (ankle[0] - knee[0], ankle[1] - knee[1])
    length = hypot(*first) * hypot(*second)
    if length:
        cosine = (first[0] * second[0] + first[1] * second[1]) / length
        return degrees(acos(max(-1, min(1, cosine))))
    return None


def point_center(row: dict, names: tuple[str, ...]) -> tuple[float, float] | None:
    xy = [(row.get(f"{name}_x"), row.get(f"{name}_y")) for name in names]
    valid = [(x, y) for x, y in xy if numeric(x) and numeric(y)]
    if valid:
        return fmean(x for x, _ in valid), fmean(y for _, y in valid)
    return None


class Timeline:
    def __init__(self, rows: list[tuple[float, dict[str, float]]]) -> None:
        self.rows = sorted(rows, key=lambda row: row[0])
        self.times = [time for time, _ in self.rows]

    def between(self, start: float, end: float) -> list[tuple[float, dict[str, float]]]:
        return self.rows[bisect_left(self.times, start):bisect_left(self.times, end)]


def summarize(rows: list[tuple[float, dict[str, float]]], *, full: bool) -> dict[str, float]:
    series = defaultdict(list)
    for time, fields in rows:
        for name, value in fields.items():
            series[name].append((time, value))
    result = {}
    for name, samples in series.items():
        vals = [value for _, value in samples]
        result[f"{name}__mean"] = fmean(vals)
        if full or name in GEOMETRY or "__passed" in name:
            result[f"{name}__max"] = max(vals)
            result[f"{name}__min"] = min(vals)
            result[f"{name}__last"] = vals[-1]
        if name.endswith(("__evaluated", "__passed")) or name.startswith("attempt__reason__"):
            result[f"{name}__count"] = sum(vals)
        if name in GEOMETRY and len(samples) > 1:
            result[f"motion__{name}__delta"] = vals[-1] - vals[0]
            result[f"motion__{name}__range"] = max(vals) - min(vals)
            velocity_samples = [
                (i, (t0 + t1) / 2, (v1 - v0) / (t1 - t0))
                for i, ((t0, v0), (t1, v1)) in enumerate(zip(samples, samples[1:]))
                if 0 < t1 - t0 <= 0.25
            ]
            speeds = [value for _, _, value in velocity_samples]
            if speeds:
                result[f"motion__{name}__speed_mean"] = fmean(speeds)
                result[f"motion__{name}__speed_max"] = max(speeds)
                result[f"motion__{name}__speed_min"] = min(speeds)
                if name == "hip_y_norm":
                    result["motion__hip_downward_seconds"] = sum(
                        samples[i + 1][0] - samples[i][0] for i, _, speed in velocity_samples if speed > 0.02
                    )
                    result["motion__hip_vertical_still_seconds"] = sum(
                        samples[i + 1][0] - samples[i][0] for i, _, speed in velocity_samples if abs(speed) <= 0.02
                    )
                if name == "torso_angle_deg":
                    result["motion__torso_fast_turn_seconds"] = sum(
                        samples[i + 1][0] - samples[i][0] for i, _, speed in velocity_samples if abs(speed) >= 60
                    )
            acceleration = [(v1 - v0) / (t1 - t0)
                            for (i, t0, v0), (j, t1, v1) in zip(velocity_samples, velocity_samples[1:])
                            if j == i + 1 and t1 > t0]
            if acceleration:
                result[f"motion__{name}__acceleration_mean"] = fmean(acceleration)
                result[f"motion__{name}__acceleration_max"] = max(acceleration)
                result[f"motion__{name}__acceleration_min"] = min(acceleration)
    for state in POSE_STATES:
        name = f"pose_state__{state}"
        samples = series.get(name, ())
        if samples:
            result[f"{name}__at_start"] = samples[0][1]
            result[f"{name}__at_end"] = samples[-1][1]
            pairs = [(t1 - t0, before, after) for (t0, before), (t1, after) in zip(samples, samples[1:])
                     if 0 < t1 - t0 <= 0.25]
            result[f"{name}__seconds"] = sum(dt for dt, before, after in pairs if before and after)
            result[f"{name}__entries"] = sum(before == 0 and after == 1 for _, before, after in pairs)
    return result


def feature_group(name: str) -> str:
    if name.startswith("motion__"):
        return "dynamics"
    if name.startswith("pose_state__"):
        return "sequence"
    if name.startswith(("state__", "rule__")):
        return "rules"
    if name.startswith("observation__bbox_fast_corner_density"):
        return "bbox_fast"
    if any(name.startswith(f"frame__{field}__") for field in FRAME_VALUES):
        return "image"
    if name.startswith("keypoint__") and "_confidence__" in name:
        return "observation_quality"
    if name.startswith(("keypoint__", "bbox_", "torso_", "hip_", "head_", "knee_", "shoulder_")):
        return "geometry"
    return "observation_quality"
