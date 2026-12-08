"""Построение inspectable HTML-отчёта из серверной ML JSONL-диагностики.

Отчёт ничего не меняет в БД и media storage. Он связывает технический
``ml_analysis`` с ``ml_job_persisted`` по job_id и создаёт относительные ссылки
на исходные JPEG, поэтому оператор может проверить каждое решение rules.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any

from terentiy_server.config.settings import ServerSettings, config_path_from_environment


MOSCOW = timezone(timedelta(hours=3), name="MSK")
FEATURE_SCHEMA_VERSION = "2"
FEATURE_RULES = (
    ("quality", "minimum_keypoint_confidence"),
    ("quality", "minimum_keypoint_span"),
    ("candidate", "body_orientation_change"),
    ("candidate", "hip_downward_speed"),
    ("candidate", "angular_velocity"),
    ("confirmation", "aspect_ratio"),
    ("confirmation", "terminal_body_angle"),
    ("confirmation", "hip_below_baseline"),
    ("confirmation", "head_at_hip"),
    ("confirmation", "track_disappearance"),
    ("confirmation", "lower_body_at_upper_body_level"),
    ("confirmation", "lying_position"),
)
FEATURE_RESULT_FIELDS = ("value", "unit", "threshold", "margin", "score", "weight", "passed", "skip_reason", "parameters")
FEATURE_BASE_FIELDS = (
    "feature_schema_version", "configuration_fingerprint", "frame_id", "agent_id", "camera_id", "captured_at",
    "source_video_name", "source_video_offset_seconds", "fall_status", "fall_detected", "track_id", "track_status",
    "candidate_score", "minimum_candidate_score", "confirmation_score", "minimum_confirmation_score",
    "candidate_started_now", "candidate_was_pending", "candidate_active", "candidate_expires_at",
    "confirmation_started_at", "confirmation_duration_seconds", "confirmation_required_duration_seconds",
)


def feature_fieldnames() -> list[str]:
    """Вернуть версионированную и независимую от входных кадров схему CSV."""
    return list(FEATURE_BASE_FIELDS) + [
        f"{stage}.{rule}.{field}"
        for stage, rule in FEATURE_RULES
        for field in FEATURE_RESULT_FIELDS
    ]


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


def export_feature_rows(records: list[dict[str, Any]], destination: Path) -> Path:
    """Выгрузить все известные признаки FrameReport в фиксированную схему CSV."""
    rows: list[dict[str, object]] = []
    for record in records:
        analysis = record.get("analysis") if isinstance(record.get("analysis"), dict) else {}
        fall = analysis.get("fall") if isinstance(analysis.get("fall"), dict) else {}
        configuration = analysis.get("rule_configuration") if isinstance(analysis.get("rule_configuration"), dict) else {}
        fingerprint = configuration.get("fingerprint")
        for track in fall.get("track_reports", []):
            if not isinstance(track, dict):
                continue
            row: dict[str, object] = {
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "configuration_fingerprint": fingerprint,
                "frame_id": record.get("frame_id"),
                "agent_id": record.get("agent_id"),
                "camera_id": record.get("camera_id"),
                "captured_at": record.get("captured_at"),
                "source_video_name": record.get("source_video_name"),
                "source_video_offset_seconds": record.get("source_video_offset_seconds"),
                "fall_status": fall.get("status"),
                "fall_detected": fall.get("detected"),
                "track_id": track.get("track_id"),
                "track_status": track.get("status"),
            }
            row.update({field: track.get(field) for field in FEATURE_BASE_FIELDS if field in track})
            for result in track.get("rule_results", []):
                if isinstance(result, dict) and isinstance(result.get("rule"), str):
                    prefix = f"{result.get('stage', 'unknown')}.{result['rule']}"
                    for field in FEATURE_RESULT_FIELDS:
                        value = result.get(field)
                        row[f"{prefix}.{field}"] = (
                            json.dumps(value, ensure_ascii=False, sort_keys=True)
                            if field == "parameters" and isinstance(value, dict) else value
                        )
            rows.append(row)
    fields = feature_fieldnames()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    return destination


def _score(fall: dict[str, Any], name: str) -> str:
    """Показать взвешенную оценку и требуемую пороговую сумму."""
    score = fall.get(name, 0)
    required = fall.get(f"{name}_required")
    return f"{score} / {required}" if required is not None else str(score)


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
    if isinstance(analysis.get("tracking"), list):
        value["привязка треков"] = analysis["tracking"]
    value["оценка кандидата"] = _score(fall, "candidate_score")
    value["оценка подтверждения"] = _score(fall, "confirmation_score")
    value["длительность confirmation"] = (
        f"{fall.get('confirmation_duration_seconds', 0)} / "
        f"{fall.get('confirmation_duration_required_seconds', 0)}"
    )
    if status == "not_candidate":
        value["пояснение"] = (
            "pose не найден; правила падения не оценивались"
            if not accepted
            else "pose найден, но ни одно правило кандидата на падение не сработало"
        )
    rendered = f"<pre>{escape(json.dumps(value, ensure_ascii=False, indent=2))}</pre>"
    attempts = diagnostics.get("attempts")
    if isinstance(attempts, list) and attempts:
        details = {"отброшено": diagnostics.get("rejected_by_rule", {}), "попытки": attempts}
        rendered += (
            '<details><summary>Качество pose и повторные попытки</summary>'
            f'<pre>{escape(json.dumps(details, ensure_ascii=False, indent=2))}</pre></details>'
        )
    return rendered


def _display(value: object) -> str:
    """Безопасно показать скалярное значение RuleResult в HTML-таблице."""
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    return escape(str(value))


def _rule_parameters(value: object) -> str:
    """Показать параметры правила без вложенного JSON."""
    if not isinstance(value, dict) or not value:
        return "—"
    return ", ".join(
        f"{escape(str(name))}={escape(str(item))}"
        for name, item in sorted(value.items())
    )


def _rule_results_table(fall: dict[str, Any]) -> str:
    """Построить явную таблицу всех RuleResult каждого track данного кадра."""
    tracks = fall.get("track_reports")
    if not isinstance(tracks, list) or not tracks:
        return "<span class=note>правила не оценивались</span>"
    rows: list[str] = []
    for track in tracks:
        if not isinstance(track, dict):
            continue
        track_id = _display(track.get("track_id"))
        status = _display(track.get("status"))
        results = track.get("rule_results")
        counterfactual_results = track.get("counterfactual_rule_results")
        if not isinstance(results, list) and not isinstance(counterfactual_results, list):
            rows.append(f"<tr><td>{track_id}</td><td>{status}</td><td colspan=11>нет результатов правил</td></tr>")
            continue
        for scope, scoped_results in (("", results), ("counterfactual/", counterfactual_results)):
            if not isinstance(scoped_results, list):
                continue
            for result in scoped_results:
                if not isinstance(result, dict):
                    continue
                rows.append(
                    "<tr>"
                    f"<td>{track_id}</td><td>{status}</td>"
                    f"<td>{scope}{_display(result.get('stage'))}</td>"
                    f"<td>{_display(result.get('rule'))}</td>"
                    f"<td>{_display(result.get('value'))}</td>"
                    f"<td>{_display(result.get('unit'))}</td>"
                    f"<td>{_display(result.get('threshold'))}</td>"
                    f"<td>{_display(result.get('margin'))}</td>"
                    f"<td>{_display(result.get('score'))}</td>"
                    f"<td>{_display(result.get('weight'))}</td>"
                    f"<td>{_display(result.get('passed'))}</td>"
                    f"<td>{_display(result.get('skip_reason'))}</td>"
                    f"<td>{_rule_parameters(result.get('parameters'))}</td>"
                    "</tr>"
                )
    if not rows:
        return "<span class=note>правила не оценивались</span>"
    return (
        '<table class="rule-results"><thead><tr>'
        '<th>Track</th><th>Статус track</th><th>Стадия</th><th>Правило</th>'
        '<th>Значение</th><th>Единица</th><th>Порог</th><th>Margin</th>'
        '<th>Score</th><th>Вес</th><th>Passed</th><th>Причина пропуска</th><th>Параметры</th>'
        '</tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
    )


def _rule_results_link(record: dict[str, Any], fall: dict[str, Any]) -> str:
    """Вернуть компактную ссылку на отдельную страницу правил данного кадра."""
    href = record.get("_rule_results_href")
    if not isinstance(href, str):
        return "<span class=note>правила не оценивались</span>"
    count = sum(
        len(track.get("rule_results", ())) + len(track.get("counterfactual_rule_results", ()))
        for track in fall.get("track_reports", ())
        if isinstance(track, dict) and isinstance(track.get("rule_results"), list)
    )
    return (
        f'<a class="rules-link" href="{escape(href, quote=True)}" target="_blank" '
        f'rel="noopener">Открыть правила ({count})</a>'
    )


def _rule_results_page(title: str, fall: dict[str, Any]) -> str:
    """Сформировать самостоятельную страницу с полной таблицей RuleResult."""
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{escape(title)}</title><style>
body{{font:14px/1.4 system-ui,sans-serif;margin:24px;color:#1f2937}}table{{border-collapse:collapse;width:100%;margin-top:16px}}th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left;vertical-align:top}}th{{background:#e2e8f0;position:sticky;top:0}}.rule-results{{font:12px/1.3 ui-monospace,Consolas,monospace;min-width:1100px}}.rule-results th{{position:static;white-space:nowrap}}.rule-results td{{white-space:nowrap}}.note{{color:#64748b}}
</style></head><body><h1>{escape(title)}</h1>{_rule_results_table(fall)}</body></html>\n'''


def _write_rule_result_pages(records: list[dict[str, Any]], destination: Path) -> None:
    """Записать таблицы правил вне главного отчёта и сохранить относительные ссылки."""
    details_directory = destination.parent / f"{destination.stem}-rules"
    analyses = [item for item in records if item.get("event_type") == "ml_analysis"]
    for number, record in enumerate(analyses, start=1):
        analysis = record.get("analysis") if isinstance(record.get("analysis"), dict) else {}
        fall = analysis.get("fall") if isinstance(analysis.get("fall"), dict) else {}
        tracks = fall.get("track_reports")
        if not isinstance(tracks, list) or not tracks:
            continue
        target = details_directory / f"frame-{number:06d}.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        video_name = str(record.get("source_video_name") or "camera")
        target.write_text(
            _rule_results_page(f"Правила: {video_name}, кадр {number}", fall), encoding="utf-8"
        )
        record["_rule_results_href"] = Path(os.path.relpath(target, destination.parent)).as_posix()


def _configuration_table(analysis: dict[str, Any]) -> str:
    """Показать единый снимок конфигурации в обозримой таблице имя/значение."""
    configuration = analysis.get("rule_configuration")
    if not isinstance(configuration, dict):
        return "<span class=note>конфигурация отсутствует</span>"

    rows: list[tuple[str, object]] = []

    def add_rows(prefix: str, value: object) -> None:
        if isinstance(value, dict):
            for name, item in sorted(value.items()):
                add_rows(f"{prefix}.{name}" if prefix else str(name), item)
        else:
            rows.append((prefix, value))

    add_rows("", configuration)
    return (
        '<table class="configuration-table"><thead><tr><th>Название</th><th>Значение</th>'
        '</tr></thead><tbody>'
        + "".join(
            f"<tr><td>{escape(name)}</td><td>{escape(json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value))}</td></tr>"
            for name, value in rows
        )
        + "</tbody></table>"
    )


def _track_ids(poses: list[object]) -> str:
    """Вернуть track ID поз текущего кадра в порядке диагностического потока."""
    track_ids: list[str] = []
    for pose in poses:
        if not isinstance(pose, dict) or pose.get("track_id") is None:
            continue
        track_ids.append(str(pose["track_id"]))
    return ", ".join(track_ids) or "—"


def _render_rows(
    analyses: list[dict[str, Any]],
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
        track_ids = _track_ids(poses)
        rows.append(
            f'<tr class="{row_class}"><td>{number}</td><td>{escape(_local_time(str(record.get("captured_at"))))}</td>'
            f'<td>{_pose_candidates(analysis, poses)}</td><td>{escape(track_ids)}</td>'
            f'<td>{_reason_json(fall, analysis)}</td><td>{_rule_results_link(record, fall)}</td>'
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
    headers = "<thead><tr><th>Кадр №</th><th>Время</th><th>Найдено pose</th><th>Track ID</th><th>Причина</th><th>Правила</th><th>Инференс, мс</th><th>Детекция</th></tr></thead>"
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
            f'<table class="frame-results">{headers}<tbody>{_render_rows(fragment_analyses, debug_images_root, report_path)}</tbody></table></section>'
        )
    first_analysis = analyses[0].get("analysis") if analyses and isinstance(analyses[0].get("analysis"), dict) else {}
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Terentiy ML diagnostics</title><style>
body{{font:14px/1.4 system-ui,sans-serif;margin:24px;color:#1f2937}}table{{border-collapse:collapse;width:100%;margin-top:16px}}th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left;vertical-align:top}}th{{background:#e2e8f0;position:sticky;top:0}}.configuration-table{{max-width:1000px}}.configuration-table td:first-child{{font-family:ui-monospace,Consolas,monospace}}.configuration-table tbody tr:nth-child(odd){{background:#f8fafc}}.configuration-table tbody tr:nth-child(even){{background:#eaf2ff}}.frame-results>thead>tr>th:nth-child(-n+4),.frame-results>tbody>tr>td:nth-child(-n+4),.frame-results>thead>tr>th:nth-child(7),.frame-results>tbody>tr>td:nth-child(7){{width:1%;white-space:nowrap}}.frame-results>tbody>tr>td:nth-child(5),.frame-results>tbody>tr>td:nth-child(6){{width:100%}}pre{{margin:0;white-space:pre-wrap;font:12px/1.35 ui-monospace,Consolas,monospace}}img{{display:block;max-width:240px;max-height:160px;object-fit:contain}}.rule-results{{font:12px/1.3 ui-monospace,Consolas,monospace;margin:0;min-width:1100px}}.rule-results th{{position:static;white-space:nowrap}}.rule-results td{{white-space:nowrap}}.fall>td{{background:#fecaca;color:#7f1d1d;font-weight:600}}.candidate>td{{background:#fef3c7;color:#78350f}}.normal>td{{background:#f8fafc}}.note{{color:#64748b}}.summary{{background:#f1f5f9;padding:12px;border-radius:6px}}nav{{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}}nav a{{background:#dbeafe;border-radius:4px;padding:6px 9px;color:#1d4ed8;text-decoration:none}}section{{margin-top:40px;scroll-margin-top:12px}}</style></head><body>
<h1>Диагностика ML сервера Terentiy</h1><p class="summary">Обработано кадров: <b>{len(analyses)}</b>.</p>
<p>Одна строка — один обработанный кадр. «Найдено pose» имеет вид «принято / найдено». Причина показана JSON-объектом; оценки имеют вид «набранная сумма / порог». В колонке «Правила» ссылка открывает полную таблицу в новой вкладке.</p>
<section class="configuration"><h2>Конфигурация правил текущего запуска</h2>{_configuration_table(first_analysis)}</section>
<nav>{''.join(navigation) or '<span class="note">Записей ml_analysis не найдено.</span>'}</nav>{''.join(sections)}</body></html>\n'''


def run(
    config_path: str | Path | None = None,
    input_directory: Path | None = None,
    output_path: Path | None = None,
    features_csv_path: Path | None = None,
) -> Path:
    """Загрузить server settings, построить отчёт и вернуть путь готового HTML."""
    settings = ServerSettings.from_file(config_path or config_path_from_environment())
    source = input_directory or settings.diagnostics.ml_jsonl_directory
    destination = output_path or settings.diagnostics.ml_jsonl_directory.parent / "ml-diagnostic-report.html"
    if not source.is_dir():
        raise FileNotFoundError(f"ML diagnostics directory does not exist: {source}")
    records = load_records(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_rule_result_pages(records, destination)
    destination.write_text(
        render_report(
            records, settings.storage.root_directory, destination,
            settings.diagnostics.debug_images_directory if settings.diagnostics.debug_images_enabled else None,
        ),
        encoding="utf-8",
    )
    if features_csv_path is not None:
        export_feature_rows(records, features_csv_path)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a clickable HTML report from Terentiy server ML diagnostics")
    parser.add_argument("--config", type=Path, default=config_path_from_environment())
    parser.add_argument("--input", type=Path, default=None, help="JSONL directory; defaults to [diagnostics].ml_jsonl_directory")
    parser.add_argument("--output", type=Path, default=None, help="HTML path; defaults beside the diagnostic directory")
    parser.add_argument("--features-csv", type=Path, default=None, help="CSV features path; disabled unless explicitly set")
    arguments = parser.parse_args()
    report_path = run(arguments.config, arguments.input, arguments.output, arguments.features_csv)
    print(f"Diagnostic report written: {report_path}")
    if arguments.features_csv is not None:
        print(f"Feature CSV written: {arguments.features_csv}")


if __name__ == "__main__":
    main()
