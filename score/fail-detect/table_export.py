"""Write the scorer's observations and rule trace as flat Parquet tables."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from terentiy_server.application.service_interfaces import MlWorkItem
from terentiy_server.ml.analyzer import FrameExtraction


TEXT, INTEGER, NUMBER, FLAG = pa.string(), pa.int64(), pa.float64(), pa.bool_()
FRAME = [
    pa.field("clip_key", TEXT, nullable=False),
    pa.field("frame_index", INTEGER, nullable=False),
    pa.field("timestamp_seconds", NUMBER, nullable=False),
]
TRACK = [pa.field("track_id", INTEGER)]
REPORT = [pa.field("track_report_index", INTEGER, nullable=False)]
RULE = [pa.field("counterfactual", FLAG, nullable=False), pa.field("rule_index", INTEGER, nullable=False)]
BBOX = ("bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max")
RECOVERY = ("cost", "elapsed_seconds", "center_distance", "keypoint_distance", "scale_ratio")


def _fields(kind: pa.DataType, *names: str) -> list[pa.Field]:
    return [pa.field(name, kind) for name in names]


def _schemas(keypoints: tuple[str, ...]) -> dict[str, pa.Schema]:
    return {
        "observations": pa.schema([
            *FRAME, *_fields(INTEGER, "observation_index", "frame_detection_count", "frame_pose_count"),
            *TRACK, *_fields(NUMBER, *BBOX, "person_confidence", "pose_confidence",
                             "seconds_since_previous_track_pose"),
            *_fields(INTEGER, "pose_crop_rotation_deg", "keypoint_count"),
            *_fields(FLAG, "pose_present"), *_fields(TEXT, "track_match_method"),
            *_fields(NUMBER, *(f"{point}_{part}" for point in keypoints for part in ("x", "y", "confidence"))),
        ]),
        "track_events": pa.schema([
            *FRAME, *TRACK, *_fields(TEXT, "event"), *_fields(INTEGER, "observation_index", "missed_frames"),
            *_fields(FLAG, "pose_missing"), *_fields(NUMBER, *RECOVERY),
        ]),
        "track_states": pa.schema([
            *FRAME, *TRACK, *REPORT,
            *_fields(TEXT, "status", "candidate_expires_at", "confirmation_started_at",
                     "confirmation_reset_reason", "confirmation_wait_reason"),
            *_fields(FLAG, "candidate_started_now", "candidate_was_pending", "candidate_active"),
            *_fields(NUMBER, "candidate_score", "confirmation_score", "minimum_candidate_score",
                     "minimum_confirmation_score", "confirmation_duration_seconds",
                     "confirmation_required_duration_seconds", "confirmation_missing_gap_seconds"),
        ]),
        "rule_results": pa.schema([
            *FRAME, *TRACK, *REPORT, *RULE, *_fields(TEXT, "rule", "stage", "unit", "skip_reason"),
            *_fields(NUMBER, "value", "threshold", "margin", "score", "weight"), *_fields(FLAG, "passed"),
        ]),
        "rule_measurements": pa.schema([
            *FRAME, *TRACK, *REPORT, *RULE, *_fields(TEXT, "name", "text_value"),
            *_fields(INTEGER, "value_index", "integer_value"),
            *_fields(NUMBER, "numeric_value"), *_fields(FLAG, "boolean_value"),
        ]),
        "pose_attempts": pa.schema([
            *FRAME, *_fields(INTEGER, "observation_index", "attempt_index", "raw_candidates", "usable_candidates"),
            *_fields(TEXT, "orientation"), *_fields(FLAG, "selected"),
        ]),
        "pose_attempt_reasons": pa.schema([
            *FRAME, *_fields(INTEGER, "observation_index", "attempt_index", "reason_index"), *_fields(TEXT, "reason"),
        ]),
    }


class TrainingTableSink:
    def __init__(self, directory: Path, keypoints: tuple[str, ...], metadata: dict[str, str]) -> None:
        self.directory = directory
        self.schemas = {name: schema.with_metadata({"schema_version": "1", **metadata})
                        for name, schema in _schemas(keypoints).items()}
        self._buffers: dict[str, list[dict[str, Any]]] = {name: [] for name in self.schemas}
        self._writers: dict[str, pq.ParquetWriter] = {}
        self._frame: dict[str, Any] = {}
        self._frame_id: str | None = None
        self._resources = ExitStack()

    def __enter__(self) -> TrainingTableSink:
        with ExitStack() as setup:
            temporary = setup.enter_context(TemporaryDirectory(dir=self.directory.parent, prefix=".tables-"))
            self._stage = Path(temporary) / "tables"
            self._stage.mkdir()
            for name, schema in self.schemas.items():
                self._writers[name] = setup.enter_context(pq.ParquetWriter(self._stage / f"{name}.parquet", schema))
            self._resources = setup.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        with self._resources:
            if exc_type is not None:
                return
            for name, writer in self._writers.items():
                self._flush(name)
                writer.close()
            self._stage.rename(self.directory)

    def _flush(self, name: str) -> None:
        buffer = self._buffers[name]
        if buffer:
            self._writers[name].write_table(pa.Table.from_pylist(buffer, schema=self.schemas[name]))
            buffer.clear()

    def _emit(self, table: str, **values: Any) -> None:
        buffer = self._buffers[table]
        buffer.append({**self._frame, **values})
        if len(buffer) >= 4096:
            self._flush(table)

    def begin_frame(self, item: MlWorkItem, clip_key: str, frame_index: int, timestamp: float) -> None:
        self._frame_id = item.frame_id
        self._frame = {"clip_key": clip_key, "frame_index": frame_index, "timestamp_seconds": timestamp}

    def _check_frame(self, item: MlWorkItem) -> None:
        if item.frame_id != self._frame_id:
            raise ValueError(f"No table context for frame {item.frame_id}")

    def record_track_gap(self, item: MlWorkItem, track_id: int, missed: int, lost: bool) -> None:
        self._check_frame(item)
        self._emit("track_events", track_id=track_id, event="lost" if lost else "missed",
                   missed_frames=missed, pose_missing=True)

    def record_analysis(self, item: MlWorkItem, extraction: FrameExtraction, fall: dict[str, Any]) -> None:
        self._check_frame(item)
        self._record_observations(extraction)
        for attempt_group in extraction.pose_diagnostics.get("attempts", ()):
            for index, attempt in enumerate(attempt_group["attempts"]):
                key = {"observation_index": attempt_group["person_index"], "attempt_index": index}
                self._emit("pose_attempts", **key, orientation=attempt["orientation"],
                           raw_candidates=attempt["raw_candidates"], usable_candidates=attempt["usable_candidates"],
                           selected=attempt["orientation"] == attempt_group["selected"])
                for reason_index, reason in enumerate(attempt["retry_reasons"]):
                    self._emit("pose_attempt_reasons", **key, reason_index=reason_index, reason=reason)
        for report_index, report in enumerate(fall["track_reports"]):
            self._record_rules(report_index, report)

    def _record_observations(self, extraction: FrameExtraction) -> None:
        counts = {"frame_detection_count": len(extraction.people), "frame_pose_count": len(extraction.tracked_poses)}
        if not extraction.people:
            self._emit("observations", **counts, observation_index=-1, pose_present=False, keypoint_count=0)
        tracking = {row["track_id"]: row for row in extraction.tracking_diagnostics}
        for index, person in enumerate(extraction.people):
            track = person.track
            pose_present = person.pose_crop_rotation_deg is not None
            points = {f"{point.name}_{part}": getattr(point, part)
                      for point in person.keypoints for part in ("x", "y", "confidence")}
            self._emit(
                "observations", **counts, **dict(zip(BBOX, person.detection.bbox_xyxy, strict=True)), **points,
                observation_index=index, person_confidence=person.detection.confidence,
                pose_present=pose_present, pose_confidence=person.pose_confidence,
                pose_crop_rotation_deg=person.pose_crop_rotation_deg, keypoint_count=len(person.keypoints),
                track_id=track.track_id if track else None, track_match_method=track.method if track else None,
                seconds_since_previous_track_pose=track.seconds_since_previous_pose if track else None,
            )
            if track is not None:
                details = tracking[track.track_id]
                self._emit("track_events", track_id=track.track_id, observation_index=index, event=track.method,
                           pose_missing=not pose_present, **{name: details.get(name) for name in RECOVERY})

    def _record_rules(self, index: int, report: dict[str, Any]) -> None:
        key = {"track_id": report["track_id"], "track_report_index": index}
        excluded = {"rule_results", "counterfactual_rule_results"}
        self._emit("track_states", track_report_index=index,
                   **{name: value for name, value in report.items() if name not in excluded})
        for counterfactual, name in ((False, "rule_results"), (True, "counterfactual_rule_results")):
            for rule_index, result in enumerate(report[name]):
                rule_key = {**key, "counterfactual": counterfactual, "rule_index": rule_index}
                self._emit("rule_results", **rule_key, **{k: v for k, v in result.items() if k != "parameters"})
                for parameter, value in result["parameters"].items():
                    if isinstance(value, (list, tuple)):
                        # Preserve empty sequences and order without nested columns.
                        for value_index, element in (enumerate(value) if value else [(-1, None)]):
                            self._record_measurement(rule_key, parameter, value_index, element)
                    else:
                        self._record_measurement(rule_key, parameter, None, value)

    def _record_measurement(self, rule_key: dict[str, Any], name: str, index: int | None, value: Any) -> None:
        column = {bool: "boolean_value", int: "integer_value", float: "numeric_value",
                  str: "text_value"}.get(type(value))
        if column is None and value is not None:
            raise TypeError(f"Unsupported value for rule measurement {name}: {type(value).__name__}")
        self._emit("rule_measurements", **rule_key, name=name, value_index=index,
                   **({column: value} if column else {}))
