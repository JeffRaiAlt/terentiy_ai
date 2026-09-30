"""Best-effort visual ML diagnostics, deliberately outside the production path."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)


class MlDebugImageWriter:
    """Save the source and a human-inspectable rendering for every ML frame.

    The worker calls this only when explicitly enabled.  A diagnostic disk or
    OpenCV failure is logged and never changes the queue/ML outcome.
    """

    SKELETON_EDGES = (
        ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    )

    def __init__(self, directory: Path, enabled: bool) -> None:
        self.directory = directory
        self.enabled = enabled

    def save(
        self, image: Any, *, source_jpeg: bytes, captured_at: datetime, frame_id: str, analysis: dict[str, Any]
    ) -> dict[str, str] | None:
        """Return source/annotated paths relative to ``directory`` when saved."""
        if not self.enabled:
            return None
        try:
            import cv2
            import numpy as np

            captured_at = captured_at.astimezone(timezone.utc)
            day = captured_at.strftime("%Y-%m-%d")
            target = self.directory / day
            target.mkdir(parents=True, exist_ok=True)
            stem = f"{captured_at.strftime('%Y%m%dT%H%M%S_%fZ')}_{frame_id}"
            raw_path = target / f"{stem}_source.jpg"
            annotated_path = target / f"{stem}_analysis.jpg"
            # Keep the exact bytes sent by the agent, not a decoded/re-encoded
            # approximation.  This makes the debug directory suitable for
            # later replay and comparison with the inference input.
            raw_path.write_bytes(source_jpeg)
            rendered = self._render(cv2, np, image, analysis)
            self._write_jpeg(cv2, annotated_path, rendered)
            return {
                "source": raw_path.relative_to(self.directory).as_posix(),
                "analysis": annotated_path.relative_to(self.directory).as_posix(),
            }
        except Exception:
            LOGGER.exception("ML debug image write failed | frame_id=%s", frame_id)
            return None

    @staticmethod
    def _write_jpeg(cv2: Any, path: Path, image: Any) -> None:
        success, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not success:
            raise RuntimeError("OpenCV failed to encode diagnostic JPEG")
        path.write_bytes(encoded.tobytes())

    def _render(self, cv2: Any, np: Any, frame: Any, analysis: dict[str, Any]) -> Any:
        poses = [item for item in analysis.get("poses", []) if isinstance(item, dict)]
        numbered_points = [
            (person_index, point)
            for person_index, pose in enumerate(poses, start=1)
            for point in pose.get("keypoints", [])
            if isinstance(point, dict)
        ]
        line_height, legend_width = 30, 620
        image_height = max(frame.shape[0], 65 + line_height * max(1, len(numbered_points)))
        image = np.full((image_height, frame.shape[1] + legend_width, 3), 255, dtype=frame.dtype)
        image[:frame.shape[0], :frame.shape[1]] = frame
        if image_height > frame.shape[0]:
            image[frame.shape[0]:, :frame.shape[1]] = (245, 245, 245)

        for person in analysis.get("people", []):
            if not isinstance(person, dict):
                continue
            self._rectangle(cv2, image, person.get("bbox_xyxy"), (255, 0, 255), "person")
        for person_index, pose in enumerate(poses, start=1):
            track_id = pose.get("track_id")
            label = f"track #{track_id}" if track_id is not None else f"pose #{person_index}"
            self._rectangle(cv2, image, pose.get("bbox_xyxy"), (255, 220, 0), label)
            by_name = {str(point.get("name")): point for point in pose.get("keypoints", []) if isinstance(point, dict)}
            for start, end in self.SKELETON_EDGES:
                first, second = by_name.get(start), by_name.get(end)
                if first is not None and second is not None:
                    cv2.line(image, self._point(first), self._point(second), (0, 220, 255), 2, cv2.LINE_AA)

        cv2.line(image, (frame.shape[1], 0), (frame.shape[1], image_height), (80, 80, 80), 2)
        fall = analysis.get("fall") if isinstance(analysis.get("fall"), dict) else {}
        decision = f"FALL: {fall.get('status', 'unknown')} | detected={bool(fall.get('detected'))}"
        cv2.putText(image, decision, (frame.shape[1] + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 180) if fall.get("detected") else (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(image, "KEYPOINTS: number / track / name / x, y / confidence", (frame.shape[1] + 14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for number, (person_index, point) in enumerate(numbered_points, start=1):
            x, y = self._point(point)
            confidence = float(point.get("confidence", 0))
            color = (0, 180, 0) if confidence > 0 else (0, 140, 255)
            cv2.circle(image, (x, y), 13, (255, 255, 255), -1)
            cv2.circle(image, (x, y), 13, color, 3)
            cv2.putText(image, str(number), (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
            track = poses[person_index - 1].get("track_id", "?")
            legend = f"{number:02d}. track {track} {point.get('name', '?')}: ({float(point.get('x', 0)):.0f}, {float(point.get('y', 0)):.0f}), conf {confidence:.2f}"
            cv2.putText(image, legend, (frame.shape[1] + 14, 55 + line_height * number), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return image

    @staticmethod
    def _point(value: dict[str, Any]) -> tuple[int, int]:
        return round(float(value.get("x", 0))), round(float(value.get("y", 0)))

    @classmethod
    def _rectangle(cls, cv2: Any, image: Any, bbox: Any, color: tuple[int, int, int], label: str) -> None:
        if not isinstance(bbox, list | tuple) or len(bbox) != 4:
            return
        x1, y1, x2, y2 = (round(float(value)) for value in bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        cv2.putText(image, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
