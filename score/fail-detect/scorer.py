"""Посчитать событийные метрики детекции падения из артефактов runner-а."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from statistics import median
from typing import Any


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    return parser.parse_args()


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def percentile95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round(0.95 * (len(ordered) - 1))
    return ordered[index]


def evaluate_clip(clip: dict[str, Any], max_delay_frames: int) -> dict[str, Any]:
    ground_truth = clip["ground_truth"]
    fps = float(clip["fps"])
    alarms = [int(item) for item in clip.get("alarm_frames", [])]
    has_fall = bool(ground_truth["has_fall"])
    touch = ground_truth["touch_floor_frame"]
    if not has_fall:
        return {
            "clip_id": clip["clip_id"], "has_fall": False, "touch_floor_frame": None,
            "first_alarm_frame": alarms[0] if alarms else None,
            "outcome": "TN" if not alarms else "FP", "delay_frames": None, "delay_seconds": None,
            "early_alarm_frames": [], "late_alarm_frames": [],
            "false_positive_alarm_frames": alarms, "alarm_count": len(alarms),
            "event_counts": {"TP": 0, "FP": len(alarms), "FN": 0},
        }
    assert isinstance(touch, int)
    early = [frame for frame in alarms if frame < touch]
    matched = [frame for frame in alarms if touch <= frame <= touch + max_delay_frames]
    late = [frame for frame in alarms if frame > touch + max_delay_frames]
    if matched:
        first = matched[0]
        false_positives = list(alarms)
        false_positives.remove(first)
        return {
            "clip_id": clip["clip_id"], "has_fall": True, "touch_floor_frame": touch,
            "first_alarm_frame": alarms[0] if alarms else None, "matched_alarm_frame": first,
            "outcome": "TP", "delay_frames": first - touch, "delay_seconds": round((first - touch) / fps, 6),
            "early_alarm_frames": early, "late_alarm_frames": late,
            "false_positive_alarm_frames": false_positives, "alarm_count": len(alarms),
            "event_counts": {"TP": 1, "FP": len(false_positives), "FN": 0},
        }
    return {
        "clip_id": clip["clip_id"], "has_fall": True, "touch_floor_frame": touch,
        "first_alarm_frame": alarms[0] if alarms else None, "matched_alarm_frame": None,
        "outcome": "FN", "delay_frames": None, "delay_seconds": None,
        "early_alarm_frames": early, "late_alarm_frames": late,
        "false_positive_alarm_frames": alarms, "alarm_count": len(alarms),
        "event_counts": {"TP": 0, "FP": len(alarms), "FN": 1},
    }


def report_value(value: Any) -> str:
    if value is None or value == []:
        return "—"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    if isinstance(value, bool):
        return "Да" if value else "Нет"
    return str(value)


def render_report(metrics: dict[str, Any]) -> str:
    overall = metrics["overall"]
    rows = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(report_value(item.get(key)))}</td>" for key in (
            "clip_id", "has_fall", "outcome", "touch_floor_frame", "first_alarm_frame", "matched_alarm_frame", "delay_frames", "delay_seconds", "alarm_count", "event_fp_count", "false_positive_alarm_frames"
        )) + "</tr>"
        for item in metrics["per_clip"]
    )
    event_cards = "".join(
        f"<div class='card'><span>{html.escape(key)}</span><b>{html.escape(report_value(value))}</b></div>"
        for key, value in overall.items()
    )
    clip_cards = "".join(
        f"<div class='card'><span>{html.escape(key)}</span><b>{html.escape(report_value(value))}</b></div>"
        for key, value in metrics["clip_level"].items()
    )
    return f"""<!doctype html><html lang='ru'><meta charset='utf-8'><title>Fail detection metrics</title>
<style>body{{font:14px system-ui;margin:28px;color:#172033}}.cards{{display:flex;gap:10px;flex-wrap:wrap}}.card{{padding:12px;border:1px solid #d8dee9;border-radius:8px;min-width:110px}}.card span{{display:block;color:#56657a}}.card b{{font-size:20px}}table{{border-collapse:collapse;margin-top:24px}}th,td{{border:1px solid #d8dee9;padding:7px 10px;text-align:left}}th{{background:#f3f6fa}}</style>
<h1>Метрики детекции падения</h1><p>Событийная метрика: первая тревога в окне от касания пола до {metrics['max_detection_delay_frames']} исходных кадров после него — TP; каждая другая тревога — FP.</p>
<p>Падение по разметке указывает, было ли в ролике истинное падение. TP — падение обнаружено в допустимом окне; FN — падение пропущено; FP — тревога на ролике без падения; TN — ролик без падения и без тревог. Даже у ролика с исходом TP или FN могут быть FP-события.</p>
<p>Первая тревога — первое срабатывание независимо от его правильности. Засчитанная тревога — первая тревога в допустимом окне падения. Касание указывается только для размеченного падения, задержка — только для засчитанной тревоги. «—» означает, что значение отсутствует или неприменимо; в списке FP — что ложных тревог нет. Номера кадров исходного видео начинаются с нуля.</p>
<h2>События</h2><div class='cards'>{event_cards}</div><h2>Ролики</h2><div class='cards'>{clip_cards}</div><table><thead><tr><th>Клип</th><th>Падение по разметке</th><th>Исход ролика</th><th>Касание, кадр</th><th>Первая тревога, кадр</th><th>Засчитанная тревога, кадр</th><th>Задержка, кадры</th><th>Задержка, с</th><th>Всего тревог</th><th>FP-событий</th><th>Ложные тревоги, кадры</th></tr></thead><tbody>{rows}</tbody></table></html>"""


def main() -> int:
    run_directory = parse_arguments().run.resolve()
    run = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    max_delay_frames = int(run["max_detection_delay_frames"])
    if max_delay_frames < 0:
        raise ValueError("max_detection_delay_frames must be non-negative")
    per_clip = [evaluate_clip(clip, max_delay_frames) for clip in run["clips"]]
    for item in per_clip:
        item["event_fp_count"] = item["event_counts"]["FP"]
    tp = sum(item["event_counts"]["TP"] for item in per_clip)
    fp = sum(item["event_counts"]["FP"] for item in per_clip)
    fn = sum(item["event_counts"]["FN"] for item in per_clip)
    delays = [float(item["delay_seconds"]) for item in per_clip if item["outcome"] == "TP"]
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 6) if precision and recall else 0.0
    metrics = {
        "schema_version": 3, "run_id": run["run_id"], "max_detection_delay_frames": max_delay_frames,
        "overall": {
            "TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "F1": f1,
            "early_alarm_positive_clips": sum(bool(item["early_alarm_frames"]) for item in per_clip if item["has_fall"]),
            "late_alarm_positive_clips": sum(bool(item["late_alarm_frames"]) for item in per_clip if item["has_fall"]),
            "median_detection_delay_seconds": round(median(delays), 6) if delays else None,
            "p95_detection_delay_seconds": percentile95(delays),
        },
        "clip_level": {
            "fall_clips": sum(item["has_fall"] for item in per_clip),
            "detected_fall_clips": sum(item["outcome"] == "TP" for item in per_clip),
            "missed_fall_clips": sum(item["outcome"] == "FN" for item in per_clip),
            "negative_clips": sum(not item["has_fall"] for item in per_clip),
            "negative_clips_with_alarm": sum(item["outcome"] == "FP" for item in per_clip),
            "negative_clips_without_alarm": sum(item["outcome"] == "TN" for item in per_clip),
            "negative_clip_false_alarm_rate": ratio(
                sum(item["outcome"] == "FP" for item in per_clip),
                sum(not item["has_fall"] for item in per_clip),
            ),
        },
        "per_clip": per_clip,
    }
    (run_directory / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_directory / "report.html").write_text(render_report(metrics), encoding="utf-8")
    print(run_directory / "report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
