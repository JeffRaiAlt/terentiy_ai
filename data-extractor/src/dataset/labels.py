"""Training labels and model-track matching from source annotations."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

BBOX = ("bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max")
Box = tuple[float, float, float, float]


def _iou(a: Box, b: Box) -> float:
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if not intersection:
        return 0.0
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


def _matched_track(path: Path, observations: list[dict]) -> int | None:
    if not path.is_file():
        return None
    documents = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(documents, dict):
        documents = [documents]
    tracks = [track for document in documents for track in document.get("tracks", ())
              if track.get("label") == "person"]
    if len(tracks) != 1:
        return None
    boxes = {
        shape["frame"]: tuple(shape["points"])
        for shape in tracks[0]["shapes"]
        if shape["type"] == "rectangle" and not shape.get("outside") and not shape.get("occluded")
        and len(shape["points"]) == 4
    }
    scores: dict[int, dict[int, float]] = defaultdict(dict)
    for row in observations:
        manual = boxes.get(row["frame_index"])
        track_id = row["track_id"]
        detected = tuple(row.get(name) for name in BBOX)
        if manual is None or track_id is None or any(x is None or not isfinite(x) for x in detected):
            continue
        value = _iou(manual, detected)
        if value >= 0.5:
            scores[track_id][row["frame_index"]] = value
    ranked = sorted(((sum(matches.values()), len(matches), track) for track, matches in scores.items()), reverse=True)
    if not ranked or ranked[0][1] < 2 or (len(ranked) > 1 and ranked[1][0] >= 0.8 * ranked[0][0]):
        return None
    return ranked[0][2]


@dataclass(frozen=True)
class ClipLabel:
    status: str
    subject_track_id: int | None = None
    fall_start_seconds: float | None = None
    touch_seconds: float | None = None

    def at(self, track_id: int | None, end: float, positive_seconds: float) -> str:
        if self.status == "negative":
            return "non_fall"
        if self.status != "matched" or track_id != self.subject_track_id:
            return "ignore"
        if end <= self.fall_start_seconds:
            return "non_fall"
        if self.touch_seconds < end <= self.touch_seconds + positive_seconds:
            return "fall"
        return "ignore"


class AnnotationCatalog:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._actions: dict[str, dict] = {}

    def load(self, clip: dict, times: dict[int, float], observations: list[dict]) -> ClipLabel:
        dataset, clip_id = clip["dataset"], clip["clip_id"]
        folder = self.root / dataset
        if dataset not in self._actions:
            source = folder / "actions.json"
            self._actions[dataset] = json.loads(source.read_text(encoding="utf-8-sig"))["clips"] if source.is_file() else {}
        entry = self._actions[dataset].get(clip_id)
        if entry is None:
            return ClipLabel("missing_annotation")
        falls = [action for action in entry["actions"] if action["action"] == "fall"]
        if not falls:
            return ClipLabel("negative" if dataset == "adl" else "missing_fall")
        if len(falls) != 1:
            return ClipLabel("multiple_falls")
        start = times.get(falls[0].get("start_action_frame"))
        touch = times.get(falls[0].get("touch_floor_frame"))
        if start is None or touch is None or start >= touch:
            return ClipLabel("invalid_fall_phase")
        track_id = _matched_track(folder / "annotations" / f"{clip_id}.json", observations)
        return ClipLabel("matched" if track_id is not None else "unmatched", track_id, start, touch)
