"""Построение inspectable HTML-отчёта из серверной ML JSONL-диагностики.

Отчёт ничего не меняет в БД и media storage. Он связывает технический
``ml_analysis`` с ``ml_job_persisted`` по job_id и создаёт относительные ссылки
на исходные JPEG, поэтому оператор может проверить каждое решение rules.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any

from terentiy_server.config.settings import ServerSettings, config_path_from_environment


MOSCOW = timezone(timedelta(hours=3), name="MSK")


def _local_time(value: str) -> str:
    """Показать UTC timestamp камеры в MSK, удобном для локального расследования."""
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(MOSCOW).strftime("%d.%m.%Y %H:%M:%S.%f")[:-3] + " MSK"


def _debug_image_link(debug_root: Path | None, report_path: Path, relative_path: object) -> str:
    """Вернуть превью финальной визуализации detector/pose, если она сохранена."""
    if debug_root is None or not isinstance(relative_path, str) or not relative_path:
        return "<span class=note>визуализация выключена</span>"
    candidate = (debug_root / relative_path).resolve()
    try:
        candidate.relative_to(debug_root.resolve())
    except ValueError:
        return "<span class=note>некорректный путь</span>"
    if not candidate.is_file():
        return "<span class=note>кадр недоступен</span>"
    href = escape(Path(os.path.relpath(candidate, report_path.parent)).as_posix(), quote=True)
    return f'<a href="{href}" target="_blank"><img src="{href}" alt="Детекция" loading="lazy"></a>'


def load_records(directory: Path) -> list[dict[str, Any]]:
    """Прочитать все корректные JSONL-события рекурсивно.

    Одна оборванная строка (например, из-за внезапной остановки worker) намеренно
    пропускается: остальные кадры должны остаться доступными для отчёта.
    """
    records: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*.jsonl")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                value["_source"] = f"{path}:{line_number}"
                records.append(value)
    return records


def _rule_list(fall: dict[str, Any], name: str) -> list[object]:
    """Получить rules из журнала, не принимая произвольную строку за список."""
    value = fall.get(name)
    return value if isinstance(value, list) else []


def _votes(fall: dict[str, Any], name: str, rules_name: str) -> str:
    """Вернуть число голосов; старые JSONL получают его из списка rules."""
    count = fall.get(name, len(_rule_list(fall, rules_name)))
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = len(_rule_list(fall, rules_name))
    required = fall.get(f"{name}_required")
    try:
        return f"{count} / {int(required)}" if required is not None else str(count)
    except (TypeError, ValueError):
        return str(count)


def _pose_candidates(analysis: dict[str, Any], poses: list[object]) -> str:
    """Вернуть accepted/raw pose-кандидатов в компактном старом формате."""
    diagnostics = analysis.get("pose_diagnostics")
    if not isinstance(diagnostics, dict):
        return str(len(poses))
    raw = diagnostics.get("raw_candidates", len(poses))
    accepted = diagnostics.get("accepted_candidates", len(poses))
    rejected = diagnostics.get("rejected_by_rule")
    if not isinstance(rejected, dict) or not rejected:
        return f"{escape(str(accepted))} / {escape(str(raw))}"
    labels = {
        "MinimumKeypointSpanRule.initial": "слишком малый размах keypoints у новой детекции (строгий порог)",
        "MinimumKeypointSpanRule.tracked": "слишком малый размах keypoints у уже отслеживаемого человека (пониженный порог)",
    }
    details = ", ".join(
        f"{escape(labels.get(str(rule), str(rule)))}: {escape(str(count))}"
        for rule, count in rejected.items()
    )
    return f"{escape(str(accepted))} / {escape(str(raw))}<br><span class=note>отброшено: {details}</span>"


def _reason_json(fall: dict[str, Any], analysis: dict[str, Any]) -> str:
    """Показать решение rules, не смешивая person/pose и кандидата на падение."""
    status = str(fall.get("status", "not_candidate"))
    decision = {
        "fall_confirmed": "ПАДЕНИЕ",
        "candidate": "КАНДИДАТ",
        "cooldown": "COOLDOWN",
        "not_candidate": "нет кандидата на падение",
    }.get(status, status)
    value: dict[str, Any] = {"решение": decision}
    if "track_id" in fall:
        value["track_id"] = fall["track_id"]
    value["люди (детектор)"] = len(analysis.get("people", [])) if isinstance(analysis.get("people"), list) else 0
    diagnostics = analysis.get("pose_diagnostics") if isinstance(analysis.get("pose_diagnostics"), dict) else {}
    accepted = diagnostics.get("accepted_candidates", len(analysis.get("poses", [])))
    raw = diagnostics.get("raw_candidates", len(analysis.get("poses", [])))
    value["pose"] = f"{accepted} / {raw}"
    value["голоса кандидата"] = _votes(fall, "candidate_votes", "candidate_rules")
    value["голоса подтверждения"] = _votes(fall, "confirmation_votes", "confirmation_rules")
    value["правила кандидата"] = [str(item) for item in _rule_list(fall, "candidate_rules")]
    value["правила подтверждения"] = [str(item) for item in _rule_list(fall, "confirmation_rules")]
    if status == "not_candidate":
        value["пояснение"] = (
            "pose не найден; правила падения не оценивались"
            if not accepted
            else "pose найден, но ни одно правило кандидата на падение не сработало"
        )
    return f"<pre>{escape(json.dumps(value, ensure_ascii=False, indent=2))}</pre>"


def _track_and_observation_numbers(
    poses: list[object], observation_counts: dict[tuple[str, object], int], agent_id: object
) -> tuple[str, str]:
    """Восстановить номера observation из упорядоченного JSONL потока по track ID."""
    track_ids: list[str] = []
    numbers: list[str] = []
    for pose in poses:
        if not isinstance(pose, dict) or pose.get("track_id") is None:
            continue
        track_id = pose["track_id"]
        key = (str(agent_id), track_id)
        observation_counts[key] = observation_counts.get(key, 0) + 1
        track_ids.append(str(track_id))
        numbers.append(str(observation_counts[key]))
    return ", ".join(track_ids) or "—", ", ".join(numbers) or "—"


def _render_rows(
    analyses: list[dict[str, Any]],
    observation_counts: dict[tuple[str, object], int],
    debug_images_root: Path | None,
    report_path: Path,
) -> str:
    """Render one compact row per analyzed frame."""
    rows: list[str] = []
    for number, record in enumerate(analyses, start=1):
        analysis = record.get("analysis") if isinstance(record.get("analysis"), dict) else {}
        fall = analysis.get("fall") if isinstance(analysis.get("fall"), dict) else {}
        status = str(fall.get("status", "unknown"))
        row_class = "fall" if bool(fall.get("detected")) else "candidate" if status in {"candidate", "cooldown"} else "normal"
        poses = analysis.get("poses") if isinstance(analysis.get("poses"), list) else []
        track_ids, observation_numbers = _track_and_observation_numbers(poses, observation_counts, record.get("agent_id"))
        rows.append(
            f'<tr class="{row_class}"><td>{number}</td><td>{escape(_local_time(str(record.get("captured_at"))))}</td>'
            f'<td>{_pose_candidates(analysis, poses)}</td><td>{escape(track_ids)}</td>'
            f'<td>{escape(observation_numbers)}</td><td>{_reason_json(fall, analysis)}</td>'
            f'<td>{escape(str(analysis.get("processing_time_ms", "—")))}</td>'
            f'<td>{_debug_image_link(debug_images_root, report_path, record.get("debug_image_path"))}</td></tr>'
        )
    return "".join(rows)


def render_report(
    records: list[dict[str, Any]], storage_root: Path, report_path: Path, debug_images_root: Path | None = None
) -> str:
    """Сформировать одну HTML-строку на ``ml_analysis`` с диагностикой rules.

    ``ml_job_persisted`` не дублирует тяжёлый JSON анализа, поэтому сначала
    строится индекс job_id -> persistence result. Затем каждая analysis-строка
    получает ID созданного FallEvent (если он был) и ссылку на тот же JPEG.
    """
    # Event/command появляются после commit queue.complete; связка по job_id
    # отражает именно один жизненный цикл кадра, а не случайную близость времени.
    analyses = [item for item in records if item.get("event_type") == "ml_analysis"]
    grouped: dict[str | None, list[dict[str, Any]]] = {}
    for record in analyses:
        video_name = record.get("source_video_name")
        key = str(video_name) if video_name else None
        grouped.setdefault(key, []).append(record)
    sections: list[str] = []
    navigation: list[str] = []
    headers = "<thead><tr><th>Кадр №</th><th>Время</th><th>Найдено pose</th><th>Track ID</th><th>Observation №</th><th>Причина</th><th>Инференс, мс</th><th>Детекция</th></tr></thead>"
    observation_counts: dict[tuple[str, object], int] = {}
    for index, (video_name, fragment_analyses) in enumerate(grouped.items(), start=1):
        anchor = f"fragment-{index}"
        title = (
            f"Видео-фрагмент: {escape(video_name)}"
            if video_name is not None
            else "Кадры без видео-фрагмента (RTSP/обычная камера)"
        )
        navigation.append(f'<a href="#{anchor}">{title}</a>')
        sections.append(
            f'<section id="{anchor}"><h2>{title}</h2><p class="summary">'
            f'Обработано кадров: <b>{len(fragment_analyses)}</b>.</p>'
            f'<table>{headers}<tbody>{_render_rows(fragment_analyses, observation_counts, debug_images_root, report_path)}</tbody></table></section>'
        )
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Terentiy ML diagnostics</title><style>
body{{font:14px/1.4 system-ui,sans-serif;margin:24px;color:#1f2937}}table{{border-collapse:collapse;width:100%;margin-top:16px}}th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left;vertical-align:top}}th{{background:#e2e8f0;position:sticky;top:0}}th:nth-child(-n+5),td:nth-child(-n+5),th:nth-child(7),td:nth-child(7){{width:1%;white-space:nowrap}}td:nth-child(6){{width:100%}}pre{{margin:0;white-space:pre-wrap;font:12px/1.35 ui-monospace,Consolas,monospace}}img{{display:block;max-width:240px;max-height:160px;object-fit:contain}}.fall td{{background:#fecaca;color:#7f1d1d;font-weight:600}}.candidate td{{background:#fef3c7;color:#78350f}}.normal td{{background:#f8fafc}}.note{{color:#64748b}}.summary{{background:#f1f5f9;padding:12px;border-radius:6px}}nav{{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}}nav a{{background:#dbeafe;border-radius:4px;padding:6px 9px;color:#1d4ed8;text-decoration:none}}section{{margin-top:40px;scroll-margin-top:12px}}</style></head><body>
<h1>Диагностика ML сервера Terentiy</h1><p class="summary">Обработано кадров: <b>{len(analyses)}</b>.</p>
<p>Одна строка — один обработанный кадр. «Найдено pose» имеет вид «принято / найдено». Номер observation восстановлен из хронологического JSONL-потока отдельно для каждого agent/track. Причина показана JSON-объектом; голоса имеют вид «сработало / требуется».</p>
<nav>{''.join(navigation) or '<span class="note">Записей ml_analysis не найдено.</span>'}</nav>{''.join(sections)}</body></html>\n'''


def run(config_path: str | Path | None = None, input_directory: Path | None = None, output_path: Path | None = None) -> Path:
    """Загрузить server settings, построить отчёт и вернуть путь готового HTML."""
    settings = ServerSettings.from_file(config_path or config_path_from_environment())
    source = input_directory or settings.diagnostics.ml_jsonl_directory
    destination = output_path or settings.diagnostics.ml_jsonl_directory.parent / "ml-diagnostic-report.html"
    if not source.is_dir():
        raise FileNotFoundError(f"ML diagnostics directory does not exist: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        render_report(
            load_records(source), settings.storage.root_directory, destination,
            settings.diagnostics.debug_images_directory if settings.diagnostics.debug_images_enabled else None,
        ),
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a clickable HTML report from Terentiy server ML diagnostics")
    parser.add_argument("--config", type=Path, default=config_path_from_environment())
    parser.add_argument("--input", type=Path, default=None, help="JSONL directory; defaults to [diagnostics].ml_jsonl_directory")
    parser.add_argument("--output", type=Path, default=None, help="HTML path; defaults beside the diagnostic directory")
    arguments = parser.parse_args()
    print(f"Diagnostic report written: {run(arguments.config, arguments.input, arguments.output)}")


if __name__ == "__main__":
    main()
