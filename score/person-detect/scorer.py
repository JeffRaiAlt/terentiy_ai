"""Посчитать presence-метрики по результатам person-detect run."""

from __future__ import annotations

import argparse
import csv
import json
import tomllib
from html import escape
from pathlib import Path
from statistics import median
from typing import Any

from evaluation_logging import configure_run_logger


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Каталог run от runner.py")
    return parser.parse_args()


def load_annotations(path: Path, clip_id: str, n_frames: int) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Actions JSON was not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    clips = payload.get("clips") if isinstance(payload, dict) else None
    clip = clips.get(clip_id) if isinstance(clips, dict) else None
    presence = clip.get("presence") if isinstance(clip, dict) else None
    if not isinstance(presence, list):
        raise ValueError(f"Missing presence for clip_id={clip_id} in {path}")
    ranges: list[dict[str, Any]] = []
    for item in presence:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid presence item for clip_id={clip_id}")
        start, end = int(item["start_frame"]), int(item["end_frame"])
        if start < 0 or end < start or end >= n_frames:
            raise ValueError(f"Invalid presence range for clip_id={clip_id}: {item}")
        ranges.append({"frame_from": start, "frame_to": end + 1, "presence": bool(item["present"]), "truncated": bool(item.get("truncated", False))})
    if not ranges or ranges[0]["frame_from"] != 0 or ranges[-1]["frame_to"] != n_frames:
        raise ValueError(f"Presence must cover every frame for clip_id={clip_id}")
    return ranges


def label_for_frame(frame_index: int, ranges: list[dict[str, Any]]) -> dict[str, Any]:
    matches = [
        item for item in ranges
        if item["frame_from"] <= frame_index and (item["frame_to"] is None or frame_index < item["frame_to"])
    ]
    if len(matches) != 1:
        raise ValueError(f"Frame {frame_index} must have exactly one annotation range; got {len(matches)}")
    return matches[0]


def empty_counts() -> dict[str, int]:
    return {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "total": 0}


def load_cvat_boxes(path: Path, n_frames: int) -> dict[int, list[tuple[float, float, float, float]]]:
    """Return visible person boxes keyed by frame from raw CVAT annotation JSON."""
    frames: dict[int, list[tuple[float, float, float, float]]] = {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        if len(payload) != 1:
            raise ValueError(f"Expected one CVAT job in {path}")
        payload = payload[0]
    if not isinstance(payload, dict) or not isinstance(payload.get("tracks"), list):
        raise ValueError(f"Invalid CVAT annotations JSON: {path}")
    for track in payload["tracks"]:
        if not isinstance(track, dict) or track.get("label") != "person":
            continue
        shapes = sorted((item for item in track.get("shapes", []) if isinstance(item, dict) and item.get("type") == "rectangle"), key=lambda item: int(item["frame"]))
        for index, box in enumerate(shapes):
            start = int(box["frame"])
            stop = int(shapes[index + 1]["frame"]) if index + 1 < len(shapes) else n_frames
            if box.get("outside", False):
                continue
            points = box.get("points", [])
            next_points = shapes[index + 1].get("points", points) if index + 1 < len(shapes) else points
            if not isinstance(points, list) or not isinstance(next_points, list) or len(points) != 4 or len(next_points) != 4:
                raise ValueError(f"Invalid person rectangle in {path}")
            for frame in range(start, min(stop, n_frames)):
                ratio = (frame - start) / (stop - start) if stop > start else 0
                frames.setdefault(frame, []).append(tuple(float(a) + (float(b) - float(a)) * ratio for a, b in zip(points, next_points)))
    return frames


def iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    intersection_left = max(left[0], right[0])
    intersection_top = max(left[1], right[1])
    intersection_right = min(left[2], right[2])
    intersection_bottom = min(left[3], right[3])
    intersection = max(0.0, intersection_right - intersection_left) * max(0.0, intersection_bottom - intersection_top)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def empty_bbox_counts() -> dict[str, int]:
    return {"tp": 0, "fn": 0, "fp": 0, "frames": 0, "ground_truth_boxes": 0, "predicted_boxes": 0}


def empty_detection_summary() -> dict[str, Any]:
    """Counts detector output independently of ground-truth annotations."""
    return {
        "frames": 0,
        "frames_with_detections": 0,
        "detected_boxes": 0,
        "frames_with_multiple_boxes": 0,
        "extra_boxes_in_multiple_box_frames": 0,
        "multiple_box_frames": [],
    }


def add_to_detection_summary(
    summary: dict[str, Any], clip_id: str, frame_index: int, box_count: int
) -> None:
    summary["frames"] += 1
    summary["detected_boxes"] += box_count
    if box_count:
        summary["frames_with_detections"] += 1
    if box_count > 1:
        summary["frames_with_multiple_boxes"] += 1
        summary["extra_boxes_in_multiple_box_frames"] += box_count - 1
        summary["multiple_box_frames"].append({
            "clip_id": clip_id,
            "frame_index": frame_index,
            "bbox_count": box_count,
        })


def bbox_metrics(counts: dict[str, int]) -> dict[str, float | int | None]:
    tp, fn, fp = counts["tp"], counts["fn"], counts["fp"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {**counts, "precision": precision, "recall": recall, "f1": f1}


def score_bbox_frame(
    counts: dict[str, int],
    ground_truth: list[tuple[float, float, float, float]],
    predictions: list[tuple[float, float, float, float]],
    threshold: float,
) -> None:
    """Greedily pair the highest-IoU person boxes, then count unmatched boxes."""
    counts["frames"] += 1
    counts["ground_truth_boxes"] += len(ground_truth)
    counts["predicted_boxes"] += len(predictions)
    pairs = sorted([
        (iou(actual, predicted), actual_index, predicted_index)
        for actual_index, actual in enumerate(ground_truth)
        for predicted_index, predicted in enumerate(predictions)
    ], reverse=True)
    matched_actual, matched_predicted = set(), set()
    for overlap, actual_index, predicted_index in pairs:
        if overlap < threshold:
            break
        if actual_index not in matched_actual and predicted_index not in matched_predicted:
            matched_actual.add(actual_index)
            matched_predicted.add(predicted_index)
    counts["tp"] += len(matched_actual)
    counts["fn"] += len(ground_truth) - len(matched_actual)
    counts["fp"] += len(predictions) - len(matched_predicted)


def cvat_path_for_clip(clip: dict[str, Any]) -> Path | None:
    configured = clip.get("cvat_annotation_path")
    return Path(configured) if configured else None


def metrics(counts: dict[str, int]) -> dict[str, float | int | None]:
    tp, fn, fp, tn = counts["tp"], counts["fn"], counts["fp"], counts["tn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {**counts, "precision": precision, "recall": recall, "f1": f1}


def macro_f1(per_clip: dict[str, dict[str, float | int | None]]) -> dict[str, float | int | None]:
    eligible = [item["f1"] for item in per_clip.values() if int(item["tp"]) + int(item["fn"]) > 0 and item["f1"] is not None]
    return {
        "value": sum(float(value) for value in eligible) / len(eligible) if eligible else None,
        "included_clips": len(eligible),
        "excluded_negative_only_clips": len(per_clip) - len(eligible),
    }


def display(value: float | int | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def render_table(
    title: str,
    overall_name: str,
    overall: dict[str, float | int | None] | None,
    per_clip: dict[str, dict[str, float | int | None]],
    columns: list[tuple[str, str]],
) -> str:
    if overall is None:
        return f"<section><h2>{escape(title)}</h2><p>Нет CVAT-разметки для bbox-проверки.</p></section>"
    header = "".join(f"<th>{escape(label)}</th>" for _, label in columns)

    def row(name: str, values: dict[str, float | int | None]) -> str:
        cells = "".join(f"<td>{display(values[key])}</td>" for key, _ in columns)
        return f"<tr><th scope=\"row\">{escape(name)}</th>{cells}</tr>"

    rows = row(overall_name, overall) + "".join(
        row(clip_id, values) for clip_id, values in sorted(per_clip.items())
    )
    return (
        f"<section><h2>{escape(title)}</h2><table><thead><tr><th>Ролик</th>{header}"
        f"</tr></thead><tbody>{rows}</tbody></table></section>"
    )


def render_settings_table(metadata: dict[str, Any], bbox_iou_threshold: float) -> str:
    detector = metadata["detector"]
    values = [
        ("Название модели", detector["detector_name"]),
        ("Provider", detector["provider"]),
        ("Файл весов", Path(detector["weights"]).name),
        ("Confidence threshold", detector["confidence_threshold"]),
        ("NMS IoU threshold", "не используется" if detector["provider"] in {"dfine", "rfdetr_large"} else detector["iou_threshold"]),
        ("Размер входа", detector["image_size"]),
        ("IoU threshold оценки", bbox_iou_threshold),
        ("Запуск", metadata["created_at"]),
    ]
    rows = "".join(
        f"<tr><th scope=\"row\">{escape(name)}</th><td>{escape(display(value) if isinstance(value, (float, int)) else str(value))}</td></tr>"
        for name, value in values
    )
    return (
        "<section><h2>Конфигурация person detector</h2><table class=\"settings\"><tbody>"
        + rows + "</tbody></table></section>"
    )


def scenario_coverage(metadata: dict[str, Any]) -> dict[str, dict[str, list[str]]] | None:
    taxonomy = metadata.get("scenario_taxonomy")
    if not isinstance(taxonomy, dict):
        return None
    coverage = {
        field: {value: [] for value in values}
        for field, values in taxonomy.items()
    }
    for clip in metadata["clips"]:
        scenario = clip.get("scenario")
        if not isinstance(scenario, dict):
            return None
        for field, raw_value in scenario.items():
            if field not in coverage:
                continue
            for value in str(raw_value).split("|"):
                if value in coverage[field]:
                    coverage[field][value].append(str(clip["clip_id"]))
    return coverage


def render_scenario_coverage(coverage: dict[str, dict[str, list[str]]] | None) -> str:
    if coverage is None:
        return ""
    groups = []
    for group_index, (field, values) in enumerate(coverage.items()):
        group_class = "scenario-group-a" if group_index % 2 == 0 else "scenario-group-b"
        value_rows = list(values.items())
        groups.append("".join(
            f"<tr class=\"{group_class}\">"
            + (
                f"<th scope=\"rowgroup\" rowspan=\"{len(value_rows)}\">{escape(field)}</th>"
                if value_index == 0 else ""
            )
            + f"<td>{escape(value)}</td>"
            f"<td>{escape(', '.join(clip_ids)) if clip_ids else '—'}</td><td>{len(clip_ids)}</td></tr>"
            for value_index, (value, clip_ids) in enumerate(value_rows)
        ))
    return (
        "<section><h2>Покрытие сценариев</h2>"
        "<p>Пустая строка означает, что в текущем запуске такого сценария нет.</p>"
        "<table><thead><tr><th>Категория</th><th>Значение</th><th>Ролики</th>"
        "<th>Кол-во роликов</th></tr></thead><tbody>"
        + "".join(groups) + "</tbody></table></section>"
    )


def render_report(result: dict[str, Any], metadata: dict[str, Any]) -> str:
    presence_columns = [
        ("total", "Кадры"), ("tp", "TP"), ("fn", "FN"), ("fp", "FP"), ("tn", "TN"),
        ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
    ]
    bbox_columns = [
        ("frames", "Кадры"), ("ground_truth_boxes", "CVAT bbox"), ("predicted_boxes", "Детектор bbox"),
        ("tp", "TP"), ("fn", "FN"), ("fp", "FP"), ("precision", "Precision"),
        ("recall", "Recall"), ("f1", "F1"),
    ]
    bbox = result["bbox_iou"]
    confidence = result["detection_confidence"]
    detection_summary = result["detection_summary"]
    detection_columns = [
        ("frames", "Кадры"), ("frames_with_detections", "Кадры с детекцией"),
        ("detected_boxes", "Детектор bbox"),
        ("frames_with_multiple_boxes", "Кадры с ≥2 bbox"),
        ("extra_boxes_in_multiple_box_frames", "Лишние bbox в этих кадрах"),
    ]
    bbox_overall = bbox["overall"]
    f1_summary = (
        "<section><h2>Сводные F1</h2><table><thead><tr><th>Метрика</th>"
        "<th>Micro-F1</th><th>Macro-F1 по роликам</th><th>Роликов в macro</th>"
        "</tr></thead><tbody>"
        f"<tr><th>Presence</th><td>{display(result['overall']['f1'])}</td>"
        f"<td>{display(result['macro_f1']['value'])}</td><td>{result['macro_f1']['included_clips']}</td></tr>"
        f"<tr><th>BBox IoU</th><td>{display(bbox_overall['f1']) if bbox_overall else '—'}</td>"
        f"<td>{display(bbox['macro_f1']['value'])}</td><td>{bbox['macro_f1']['included_clips']}</td></tr>"
        "</tbody></table><p>Micro-F1 считается по суммарным TP/FP/FN всех кадров или bbox; "
        "macro-F1 — это среднее F1 по роликам.</p></section>"
    )
    return (
        "<!doctype html><html lang=\"ru\"><meta charset=\"utf-8\">"
        "<title>Оценка обнаружения человека</title><style>"
        "body{font:16px system-ui,sans-serif;margin:32px;color:#1f2937;background:#f8fafc}"
        "h1{margin-bottom:4px}section{background:#fff;padding:20px 24px;margin-top:20px;"
        "border-radius:10px;box-shadow:0 1px 3px #0001;overflow:auto}"
        "table{border-collapse:collapse;width:100%;min-width:740px}th,td{padding:9px 11px;"
        "border-bottom:1px solid #e5e7eb;text-align:right;white-space:nowrap}"
        "thead th{background:#eff6ff}th:first-child{font-weight:650;text-align:left}"
        "tbody tr:first-child{background:#f0fdf4;font-weight:650}"
        ".scenario-group-a>*{background:#eff6ff}.scenario-group-b>*{background:#fefce8}"
        ".scenario-group-a th,.scenario-group-b th{vertical-align:middle}</style>"
        f"<h1>Оценка обнаружения человека: {escape(str(result['run_id']))}</h1>"
        + f1_summary
        + "<p>Основная метрика при наличии CVAT — BBox IoU: TP — совпавшая с человеком "
        "детекция; FN — пропущенный человек; FP — лишняя или несовпавшая детекция.</p>"
        + render_settings_table(metadata, bbox["iou_threshold"])
        + render_scenario_coverage(result["scenario_coverage"])
        + render_table(
            f"BBox IoU: расположение человека (порог IoU {bbox['iou_threshold']})",
            "Все CVAT-клипы", bbox["overall"], bbox["per_clip"], bbox_columns,
        )
        + render_table(
            "Выход детектора: количество рамок",
            "Все ролики", detection_summary["overall"], detection_summary["per_clip"], detection_columns,
        )
        + "<p><strong>Presence — резервная метрика без CVAT.</strong> Она проверяет только: "
        "есть ли в кадре хоть одна детекция и есть ли в разметке хоть один человек. "
        "Положение рамки не учитывается, поэтому для CVAT-размеченных роликов это "
        "вспомогательная, а не итоговая оценка.</p>"
        + render_table("Presence: проверяет только факт наличия человека в кадре", "Все ролики", result["overall"], result["per_clip"], presence_columns)
        + "<section><h2>Confidence детекций</h2><table><thead><tr><th>Количество bbox</th>"
        "<th>Минимум</th><th>Медиана</th><th>Максимум</th></tr></thead><tbody><tr>"
        f"<td>{display(confidence['count'])}</td><td>{display(confidence['min'])}</td>"
        f"<td>{display(confidence['median'])}</td><td>{display(confidence['max'])}</td>"
        "</tr></tbody></table></section></html>"
    )


def main() -> int:
    run_directory = parse_arguments().run.resolve()
    if not run_directory.is_dir():
        raise FileNotFoundError(f"Run directory was not found: {run_directory}")
    logger = configure_run_logger(run_directory)
    logger.info("Metrics scoring started | run_directory=%s", run_directory)
    metadata_path, prediction_path = run_directory / "run.json", run_directory / "predictions.jsonl"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        annotations = {
            item["clip_id"]: load_annotations(Path(item["actions_file"]), item["clip_id"], int(item["n_frames"]))
            for item in metadata["clips"]
        }
        score_config = tomllib.loads(Path(metadata["score_config"]).read_text(encoding="utf-8"))
        bbox_config = score_config.get("bbox", {})
        iou_threshold = float(bbox_config.get("iou_threshold", 0.5))
        if not 0 < iou_threshold <= 1:
            raise ValueError("bbox.iou_threshold must be greater than 0 and at most 1")
        cvat_annotations = {
            item["clip_id"]: load_cvat_boxes(path, int(item["n_frames"]))
            for item in metadata["clips"]
            if item.get("bbox_annotation_path")
            if (path := Path(str(item["bbox_annotation_path"]))).is_file()
        }
        logger.info("Annotations loaded | clips=%s", ", ".join(annotations))
        logger.info("CVAT bbox annotations loaded | clips=%s", ", ".join(cvat_annotations) or "none")
        counts, per_clip = empty_counts(), {}
        bbox_counts, bbox_per_clip = empty_bbox_counts(), {}
        detection_counts, detection_per_clip = empty_detection_summary(), {}
        confidences: list[float] = []
        with prediction_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                prediction = json.loads(line)
                clip_id = prediction["clip_id"]
                clip_counts = per_clip.setdefault(clip_id, empty_counts())
                clip_detection_counts = detection_per_clip.setdefault(clip_id, empty_detection_summary())
                detections = prediction["detections"]
                add_to_detection_summary(
                    detection_counts, clip_id, int(prediction["frame_index"]), len(detections)
                )
                add_to_detection_summary(
                    clip_detection_counts, clip_id, int(prediction["frame_index"]), len(detections)
                )
                label = label_for_frame(int(prediction["frame_index"]), annotations[clip_id])
                for target in (counts, clip_counts):
                    target["total"] += 1
                    detected = bool(prediction["person_detected"])
                    if label["presence"]:
                        target["tp" if detected else "fn"] += 1
                    else:
                        target["fp" if detected else "tn"] += 1
                if clip_id in cvat_annotations:
                    clip_bbox_counts = bbox_per_clip.setdefault(clip_id, empty_bbox_counts())
                    predicted_boxes = [tuple(float(value) for value in item["bbox_xyxy"]) for item in detections]
                    actual_boxes = cvat_annotations[clip_id].get(int(prediction["frame_index"]), [])
                    score_bbox_frame(bbox_counts, actual_boxes, predicted_boxes, iou_threshold)
                    score_bbox_frame(clip_bbox_counts, actual_boxes, predicted_boxes, iou_threshold)
                confidences.extend(float(item["confidence"]) for item in detections)
        per_clip_metrics = {clip_id: metrics(value) for clip_id, value in per_clip.items()}
        result = {
            "schema_version": 1,
            "run_id": metadata["run_id"],
            "scenario_coverage": scenario_coverage(metadata),
            "overall": metrics(counts),
            "per_clip": per_clip_metrics,
            "macro_f1": macro_f1(per_clip_metrics),
            "bbox_iou": {
                "iou_threshold": iou_threshold,
                "annotated_clips": sorted(cvat_annotations),
                "overall": bbox_metrics(bbox_counts) if cvat_annotations else None,
                "per_clip": (bbox_per_clip_metrics := {clip_id: bbox_metrics(value) for clip_id, value in bbox_per_clip.items()}),
                "macro_f1": macro_f1(bbox_per_clip_metrics),
            },
            "detection_summary": {
                "overall": detection_counts,
                "per_clip": detection_per_clip,
            },
            "detection_confidence": {
                "count": len(confidences),
                "min": min(confidences) if confidences else None,
                "median": median(confidences) if confidences else None,
                "max": max(confidences) if confidences else None,
            },
        }
        (run_directory / "metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        report = render_report(result, metadata)
        (run_directory / "report.html").write_text(report, encoding="utf-8")
        logger.info("Metrics scoring completed | overall=%s", json.dumps(result["overall"], ensure_ascii=False))
        print(json.dumps(result["overall"], ensure_ascii=False))
        return 0
    except Exception:
        logger.exception("Metrics scoring failed | run_directory=%s", run_directory)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
