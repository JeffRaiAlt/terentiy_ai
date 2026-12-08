"""Decode source frames and convert the production ML result into flat rows."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

import av
import cv2

from terentiy_server.application.service_interfaces import MlWorkItem
from terentiy_server.config.settings import MlConfig
from terentiy_server.ml.analyzer import ServerFrameAnalyzer
from terentiy_server.ml.providers import COCO_KEYPOINT_NAMES

from catalog import Clip, ExtractionSettings


class VideoExtractor:
    def __init__(self, settings: ExtractionSettings, ml: MlConfig) -> None:
        self.settings = settings
        self.analyzer = ServerFrameAnalyzer(ml)

    @contextmanager
    def open(self, clip: Clip) -> Iterator[tuple[float, Iterator[dict[str, object]]]]:
        with av.open(str(clip.video_path)) as container:
            if not container.streams.video:
                raise ValueError(f"{clip.key}: no video stream")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 0)
            if fps <= 0 or abs(fps - clip.fps) > self.settings.fps_tolerance:
                raise ValueError(f"{clip.key}: container FPS {fps} differs from manifest {clip.fps}")
            yield fps, self._rows(clip, container.decode(stream), fps)

    def _rows(self, clip: Clip, frames: Iterator[av.VideoFrame], fps: float) -> Iterator[dict[str, object]]:
        frame_count = 0
        local_track_ids: dict[int, int] = {}
        first_pts = None
        previous_seconds = None
        for index, frame in enumerate(frames):
            if frame_count >= clip.n_frames:
                raise ValueError(f"{clip.key}: decoded more than {clip.n_frames} frames")
            if (frame.width, frame.height) != (clip.width, clip.height):
                raise ValueError(f"{clip.key}: unexpected frame size {frame.width}x{frame.height} at frame {index}")
            if self.settings.timestamp_source == "container_pts":
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"{clip.key}: missing container PTS at frame {index}")
                pts = frame.pts * frame.time_base
                if first_pts is None:
                    first_pts = pts
                seconds = float(pts - first_pts)
                if previous_seconds is not None and seconds <= previous_seconds:
                    raise ValueError(f"{clip.key}: non-increasing container PTS at frame {index}")
            else:
                seconds = index / fps
            previous_seconds = seconds

            image = frame.to_ndarray(format="bgr24")
            if self.settings.jpeg_roundtrip:
                success, jpeg = cv2.imencode(".jpg", image)
                if not success:
                    raise ValueError(f"{clip.key}: cannot JPEG-encode frame {index}")
                image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"{clip.key}: cannot JPEG-decode frame {index}")
            frame_id = f"{clip.key}:{index}"
            item = MlWorkItem(
                job_id=frame_id, frame_id=frame_id, agent_id="data-extractor", camera_id="source-video",
                captured_at=datetime.fromtimestamp(seconds, timezone.utc), media_id=frame_id,
                storage_key="", attempt=1, source_video_name=clip.key,
                source_video_started_at_seconds=0.0, source_video_offset_seconds=seconds,
            )
            result = self.analyzer.extract_frame(item, image)
            base = {
                "clip_key": clip.key,
                "frame_index": index,
                "timestamp_seconds": seconds,
                "frame_detection_count": len(result.people),
                "frame_pose_count": len(result.tracked_poses),
            }
            if not result.people:
                yield {**base, "observation_index": -1, "pose_present": False, "keypoint_count": 0}
            for observation_index, person in enumerate(result.people):
                x_min, y_min, x_max, y_max = person.detection.bbox_xyxy
                track = person.track
                track_id = local_track_ids.setdefault(track.track_id, len(local_track_ids) + 1) if track else None
                row = {
                    **base,
                    "observation_index": observation_index,
                    "bbox_x_min": x_min, "bbox_y_min": y_min,
                    "bbox_x_max": x_max, "bbox_y_max": y_max,
                    "person_confidence": person.detection.confidence,
                    "pose_present": person.pose_crop_rotation_deg is not None,
                    "pose_confidence": person.pose_confidence,
                    "pose_crop_rotation_deg": person.pose_crop_rotation_deg,
                    "keypoint_count": len(person.keypoints),
                    "track_id": track_id,
                    "track_match_method": track.method if track is not None else None,
                    "seconds_since_previous_track_pose": (
                        track.seconds_since_previous_pose if track is not None else None
                    ),
                }
                for point in person.keypoints:
                    if point.name not in COCO_KEYPOINT_NAMES:
                        raise ValueError(f"{clip.key}: non-COCO keypoint {point.name!r} in V1 extraction")
                    row[f"{point.name}_x"] = point.x
                    row[f"{point.name}_y"] = point.y
                    row[f"{point.name}_confidence"] = point.confidence
                yield row
            frame_count += 1
        if frame_count != clip.n_frames:
            raise ValueError(f"{clip.key}: decoded {frame_count} frames, expected {clip.n_frames}")
