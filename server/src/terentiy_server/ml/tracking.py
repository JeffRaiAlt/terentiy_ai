"""Conservative recovery of recent tracks after a large change of pose."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from math import hypot, isfinite
from statistics import median
from typing import Sequence

from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation


@dataclass(frozen=True)
class TrackingRecovery:
    max_gap_seconds: float = 1.0
    max_center_distance: float = 0.75
    max_keypoint_distance: float = 0.75
    max_scale_ratio: float = 3.0
    ambiguity_margin: float = 0.15

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"tracking_recovery_{field.name} must be finite and positive")
        if self.max_scale_ratio < 1:
            raise ValueError("tracking_recovery_max_scale_ratio must be at least 1")

    @classmethod
    def from_config(cls, config: object) -> TrackingRecovery:
        return cls(**{
            name: getattr(config, f"tracking_recovery_{name}", default)
            for name, default in vars(cls()).items()
        })


def recovery_evidence(
    previous: PoseObservation | None,
    bbox: tuple[float, float, float, float],
    keypoints: Sequence[Keypoint],
    at: datetime,
    confidence_threshold: float,
    policy: TrackingRecovery,
) -> dict[str, float] | None:
    """Return a normalized matching cost; lower is better, None rejects a pair.

    Body orientation and box aspect ratio may change freely. Recovery still
    requires a recent observation, bounded displacement and plausible size.
    Two corresponding torso landmarks prevent a toy's elbow-only pose from
    inheriting a person's track. Without torso evidence require strong box
    containment, including person detections temporarily missing a pose.
    """
    if previous is None:
        return None
    elapsed = (at - previous.captured_at).total_seconds()
    if not 0 < elapsed <= policy.max_gap_seconds:
        return None
    old = previous.bbox_xyxy
    if not all(isfinite(v) for v in (*old, *bbox)):
        return None
    ow, oh = old[2] - old[0], old[3] - old[1]
    nw, nh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if min(ow, oh, nw, nh) <= 0:
        return None
    old_diagonal, new_diagonal = hypot(ow, oh), hypot(nw, nh)
    scale_ratio = max(old_diagonal, new_diagonal) / min(old_diagonal, new_diagonal)
    if scale_ratio > policy.max_scale_ratio:
        return None
    # Use the old scale: a large new box must not make an arbitrary jump cheap.
    center_distance = hypot((bbox[0] + bbox[2] - old[0] - old[2]) / 2,
                            (bbox[1] + bbox[3] - old[1] - old[3]) / 2) / old_diagonal
    if center_distance > policy.max_center_distance:
        return None
    torso = {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}
    old_points = {p.name: p for p in previous.keypoints if p.name in torso and p.confidence >= confidence_threshold}
    points = {p.name: p for p in keypoints if p.name in torso and p.confidence >= confidence_threshold}
    distances = [hypot(points[name].x - p.x, points[name].y - p.y) / old_diagonal
                 for name, p in old_points.items() if name in points]
    if len(distances) >= 2:
        point_distance = median(distances)
        if not isfinite(point_distance) or point_distance > policy.max_keypoint_distance:
            return None
        cost = 0.6 * point_distance + 0.4 * center_distance
    else:
        intersection = max(0.0, min(old[2], bbox[2]) - max(old[0], bbox[0])) * max(
            0.0, min(old[3], bbox[3]) - max(old[1], bbox[1]))
        containment = intersection / min(ow * oh, nw * nh)
        if containment < 0.5 or center_distance > min(0.5, policy.max_center_distance):
            return None
        point_distance = -1.0
        cost = 0.6 * (1 - containment) + 0.4 * center_distance
    return {"cost": cost, "elapsed_seconds": elapsed, "center_distance": center_distance,
            "keypoint_distance": point_distance, "scale_ratio": scale_ratio}


def unambiguous_recoveries(
    pairs: dict[tuple[int, int], dict[str, float]], margin: float,
) -> list[tuple[int, int]]:
    """Accept only mutual best matches with a gap to alternatives on both sides.

    Include already matched tracks/detections among alternatives: an unmatched
    duplicate must not steal an old track from an already assigned person.
    """
    result = []
    for (track_id, index), evidence in sorted(pairs.items()):
        alternatives = [other["cost"] for key, other in pairs.items()
                        if key != (track_id, index) and (key[0] == track_id or key[1] == index)]
        if alternatives and min(alternatives) - evidence["cost"] < margin:
            continue
        result.append((track_id, index))
    return result
