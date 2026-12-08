"""Compare YOLO26-L, D-FINE-M and optionally RF-DETR Large on identical video frames."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from terentiy_server.config.settings import ServerSettings
from terentiy_server.domain.types import PersonProvider
from terentiy_server.ml.providers import create_person_detector


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=root / "server/config/server.toml")
    parser.add_argument("--samples", type=int, default=8, help="Evenly spaced frames per video")
    parser.add_argument("--device", help="Override configured ML device")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-rfdetr", action="store_true", help="Also run RF-DETR Large at native 704x704")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    import cv2
    import numpy as np

    config = ServerSettings.from_file(args.config).ml
    device = args.device or config.device
    output = args.output or root / "server/var/dfine-comparison" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    models = {
        "yolo26l": replace(config.person, provider=PersonProvider.ULTRALYTICS, weights=root / "server/models/yolo26l.pt", image_size=640),
        "dfine_m": replace(config.person, provider=PersonProvider.DFINE, weights=root / "server/models/dfine_m_coco.onnx", image_size=640),
    }
    if args.include_rfdetr:
        models["rfdetr_large"] = replace(config.person, provider=PersonProvider.RFDETR_LARGE, weights=root / "server/models/rf-detr-large-2026.pth", image_size=704)
    detectors = {name: create_person_detector(settings, device) for name, settings in models.items()}
    records, gallery = [], []
    warmed = set()
    for video_index, video in enumerate(args.videos):
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            for frame_index in sorted(set(np.linspace(0, max(0, count - 1), args.samples, dtype=int).tolist())):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode {video} frame {frame_index}")
                panels = []
                record = {"video": str(video.resolve()), "frame": frame_index, "seconds": frame_index / fps if fps else None, "models": {}}
                for name, detector in detectors.items():
                    if name not in warmed:
                        detector.detect(image)
                        warmed.add(name)
                    started = perf_counter()
                    people = detector.detect(image)
                    duration = (perf_counter() - started) * 1000
                    record["models"][name] = {"duration_ms": duration, "people": [asdict(person) for person in people]}
                    panel = image.copy()
                    for person in people:
                        x1, y1, x2, y2 = map(round, person.bbox_xyxy)
                        cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(panel, f"{person.confidence:.2f}", (x1, max(20, y1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    panel = cv2.resize(panel, (640, max(1, round(panel.shape[0] * 640 / panel.shape[1]))))
                    cv2.rectangle(panel, (0, 0), (640, 30), (0, 0, 0), -1)
                    cv2.putText(panel, f"{name}: {len(people)} people, {duration:.1f} ms", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    panels.append(panel)
                filename = f"video-{video_index}-frame-{frame_index}.jpg"
                if not cv2.imwrite(str(output / filename), np.hstack(panels)):
                    raise RuntimeError(f"Cannot write {filename}")
                gallery.append(f"<p>{html.escape(video.name)} / frame {frame_index}</p><img loading='lazy' src='{filename}' style='max-width:100%'>")
                records.append(record)
        finally:
            capture.release()
    summary = {
        "device": device, "frames": len(records),
        "note": "Unlabelled visual comparison; counts are not accuracy metrics. YOLO/D-FINE at 640; RF-DETR Large (if included) at native 704, eager FP32. Preprocessing included, warm-up excluded; backends differ.",
        "models": {name: {
            "config": asdict(models[name]),
            "providers": detector.session.get_providers() if hasattr(detector, "session") else [detector.device],
            "median_ms": median(record["models"][name]["duration_ms"] for record in records),
            "frames_with_people": sum(bool(record["models"][name]["people"]) for record in records),
        } for name, detector in detectors.items()},
    }
    (output / "results.json").write_text(json.dumps({"summary": summary, "frames": records}, indent=2, default=str), encoding="utf-8")
    title = " / ".join(models)
    (output / "report.html").write_text("<!doctype html><meta charset='utf-8'><title>" + html.escape(title) + "</title><h1>" + html.escape(title) + "</h1><pre>" + html.escape(json.dumps(summary, indent=2, default=str)) + "</pre>" + "".join(gallery), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print(f"Report: {(output / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
