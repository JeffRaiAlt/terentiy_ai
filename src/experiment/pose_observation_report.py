"""Offline-отчёт о непрерывности pose observations и причинах временных разрывов."""

from __future__ import annotations

import json
import re
import shutil
from html import escape
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


# IDE entry point: изменяйте параметры здесь, командная строка не требуется.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OBSERVATIONS_DIRECTORY = PROJECT_ROOT / "var" / "pose-observations"
AGENT_LOG_PATH = PROJECT_ROOT / "var" / "logs" / "agent.log"
REPORTS_DIRECTORY = PROJECT_ROOT / "var" / "pose-observation-reports"
ML_DIAGNOSTICS_DIRECTORY = PROJECT_ROOT / "var" / "ml-diagnostics"
POSE_DIAGNOSTICS_DIRECTORY = PROJECT_ROOT / "var" / "pose-diagnostics"
LOGS_DIRECTORY = PROJECT_ROOT / "var" / "logs"
# При рабочем pose-интервале 0.5 с пропуском считаем только паузу более 1 с.
TIME_GAP_SECONDS = 1.0
REPORT_TIMEZONE = timezone(timedelta(hours=3), name="MSK")

# Режим подготовки чистого прогона. Установите True, запустите этот файл один раз,
# затем верните False и запускайте агент. Скрипт очистит только перечисленные ниже
# каталоги и завершится, не создавая отчёт из уже удалённых/старых журналов.
CLEAR_PREVIOUS_RESULTS = False
#CLEAR_PREVIOUS_RESULTS = True
CLEANUP_DIRECTORIES = (
    ML_DIAGNOSTICS_DIRECTORY,
    POSE_DIAGNOSTICS_DIRECTORY,
    LOGS_DIRECTORY,
    OBSERVATIONS_DIRECTORY,
    REPORTS_DIRECTORY,
)


FILTER_RE = re.compile(
    r"Pose filtering \| raw_people=(?P<raw>\d+) \| accepted=(?P<accepted>\d+) \| "
    r"no_confident_keypoints=(?P<empty>\d+) \| rejected_by_min_span=(?P<span>\d+)"
)
POSE_RE = re.compile(
    r"Pose detection complete \| (?:raw_people=\d+ \| )?people=(?P<people>\d+) .*? "
    r"inference_ms=(?P<inference>[\d.]+) .*?diagnostic_image="
    r"(?P<diagnostic>(?P<timestamp>\d{8}T\d{6}_\d{6}Z)_pose_people-\d+\.jpg)"
)
POSE_PIPELINE_RE = re.compile(
    r"Pose pipeline diagnostic \| camera=.*? \| captured_at=(?P<timestamp>\S+) \| model=.*? \| "
    r"raw_people=(?P<raw>\d+) \| accepted_people=(?P<accepted>\d+) \| "
    r"rejected_by_rules=(?P<rules>.*?) \| raw_candidates="
)
ML_RE = re.compile(
    r"ML inference complete \| camera=.*? \| captured_at=(?P<timestamp>\S+) \| "
    r"people=(?P<people>\d+) \| present="
)
ML_DIAGNOSTIC_RE = re.compile(
    r"ML diagnostic image saved \| path=.*?(?P<timestamp>\d{8}T\d{6}_\d{6}Z)_"
    r"(?:person|no-person)_count-(?P<people>\d+)"
)
RULE_RE = re.compile(
    r"Pose rule rejected candidates \| rule=(?P<rule>\w+) \| input=\d+ \| output=\d+ \| "
    r"rejected=(?P<rejected>\d+)"
)
FRAGMENT_RE = re.compile(r"Video fragment opened \| file=(?P<path>.+?\.mp4) \| fps=")


@dataclass(frozen=True)
class Observation:
    line: int
    observed_at: datetime
    session_id: str
    track_id: int | None
    sequence_number: int
    fall_detected: bool = False
    fall_rule: str | None = None
    fall_detail: str | None = None
    analysis_status: str = "not_candidate"
    triggered_rules: tuple[str, ...] = ()
    candidate_votes: int = 0
    candidate_votes_required: int = 1
    confirmation_votes: int = 0
    confirmation_votes_required: int = 1


@dataclass(frozen=True)
class PoseLogEvent:
    observed_at: datetime
    people: int
    inference_ms: float
    filter_counts: dict[str, int] | None
    rule_rejections: dict[str, int]
    video_fragment: str | None
    raw_people: int | None = None
    rejected_by_rules: str = "нет данных"
    diagnostic_image: str | None = None


@dataclass(frozen=True)
class MlLogEvent:
    """Результат обычной person-детекции, запущенной по своему расписанию."""

    observed_at: datetime
    people: int


def parse_timestamp(value: str) -> datetime:
    """Прочитать ISO-8601 timestamp JSONL либо timestamp diagnostic filename."""
    if "_" in value:
        return datetime.strptime(value, "%Y%m%dT%H%M%S_%fZ").replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_observations(path: Path) -> list[Observation]:
    """Загрузить минимальные поля, достаточные для анализа треков."""
    observations: list[Observation] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        analysis = row.get("analysis", {})
        observations.append(Observation(
            line=line_number,
            observed_at=parse_timestamp(row["observed_at"]),
            session_id=str(row["session_id"]),
            track_id=row["track_id"],
            sequence_number=int(row["sequence_number"]),
            fall_detected=bool(analysis.get("fall_detected", False)),
            fall_rule=analysis.get("rule"),
            fall_detail=analysis.get("detail"),
            analysis_status=str(analysis.get("status", "not_candidate")),
            triggered_rules=tuple(str(item) for item in analysis.get("triggered_rules", [])),
            candidate_votes=int(analysis.get("candidate_votes", 0)),
            candidate_votes_required=int(analysis.get("candidate_votes_required", 1)),
            confirmation_votes=int(analysis.get("confirmation_votes", 0)),
            confirmation_votes_required=int(analysis.get("confirmation_votes_required", 1)),
        ))
    return observations


def load_agent_log(path: Path) -> tuple[list[PoseLogEvent], list[MlLogEvent]]:
    """Выделить pose-кадры и применённый непосредственно перед ними фильтр."""
    events: list[PoseLogEvent] = []
    pending_filter: dict[str, int] | None = None
    pending_rule_rejections: Counter[str] = Counter()
    pending_pipeline: tuple[int, str] | None = None
    ml_events: dict[datetime, MlLogEvent] = {}
    active_video_fragment: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        fragment_match = FRAGMENT_RE.search(line)
        if fragment_match:
            active_video_fragment = Path(fragment_match.group("path")).name
            continue
        filter_match = FILTER_RE.search(line)
        if filter_match:
            pending_filter = {name: int(value) for name, value in filter_match.groupdict().items()}
            continue
        rule_match = RULE_RE.search(line)
        if rule_match:
            pending_rule_rejections[rule_match.group("rule")] += int(rule_match.group("rejected"))
            continue
        pipeline_match = POSE_PIPELINE_RE.search(line)
        if pipeline_match:
            groups = pipeline_match.groupdict()
            pending_pipeline = (int(groups["raw"]), groups["rules"])
            continue
        ml_match = ML_RE.search(line) or ML_DIAGNOSTIC_RE.search(line)
        if ml_match:
            groups = ml_match.groupdict()
            timestamp = parse_timestamp(groups["timestamp"])
            ml_events[timestamp] = MlLogEvent(timestamp, int(groups["people"]))
            continue
        pose_match = POSE_RE.search(line)
        if pose_match:
            groups = pose_match.groupdict()
            events.append(PoseLogEvent(
                observed_at=parse_timestamp(groups["timestamp"]),
                people=int(groups["people"]),
                inference_ms=float(groups["inference"]),
                filter_counts=pending_filter,
                rule_rejections=dict(pending_rule_rejections),
                video_fragment=active_video_fragment,
                raw_people=pending_pipeline[0] if pending_pipeline else None,
                rejected_by_rules=pending_pipeline[1] if pending_pipeline else "нет данных",
                diagnostic_image=groups["diagnostic"],
            ))
            pending_filter = None
            pending_rule_rejections.clear()
            pending_pipeline = None
    return events, sorted(ml_events.values(), key=lambda event: event.observed_at)


def percentile(values: list[float], fraction: float) -> float:
    """Вернуть ближайший percentile без внешних зависимостей."""
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def format_local_time(value: datetime) -> str:
    """Показать timestamp в единой для журналов и отчётов зоне Europe/Moscow."""
    return value.astimezone(REPORT_TIMEZONE).strftime("%d.%m.%Y %H:%M:%S.%f")[:-3] + " MSK"


def video_fragment_for(group: list[Observation], events: list[PoseLogEvent]) -> str:
    """Найти преобладающий video fragment среди pose-кадров данного трека."""
    fragments = Counter(
        event.video_fragment
        for event in events
        if group[0].observed_at <= event.observed_at <= group[-1].observed_at
        and event.video_fragment is not None
    )
    return fragments.most_common(1)[0][0] if fragments else "не найден в agent.log"


def closest_ml_event(value: datetime, events: list[MlLogEvent]) -> MlLogEvent | None:
    """Вернуть ближайшую по времени обычную детекцию; она может быть другим кадром."""
    return min(events, key=lambda event: abs((event.observed_at - value).total_seconds()), default=None)


def diagnostic_cell(event: PoseLogEvent) -> str:
    """Показать имя pose-JPEG и дать локальную ссылку, пока файл не удалён лимитом хранения."""
    if event.diagnostic_image is None:
        return "—"
    name = escape(event.diagnostic_image)
    path = PROJECT_ROOT / "var" / "pose-diagnostics" / event.diagnostic_image
    if not path.is_file():
        return f"{name} <span class=\"note\">(файл удалён)</span>"
    return f"<a href=\"../../pose-diagnostics/{name}\" target=\"_blank\">{name}</a>"


def clear_previous_results() -> None:
    """Удалить результаты прошлого прогона, сохранив сами рабочие каталоги."""
    for directory in CLEANUP_DIRECTORIES:
        if directory.exists():
            if not directory.is_dir():
                raise NotADirectoryError(f"Cleanup target is not a directory: {directory}")
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Cleaned: {directory}")


def render_report(
    observations: list[Observation], events: list[PoseLogEvent], ml_events: list[MlLogEvent],
    gap_seconds: float, source_path: Path,
) -> str:
    """Сформировать HTML-таблицу всех pose-кадров без изменения исходных данных."""
    if not observations:
        return "<!doctype html><meta charset=\"utf-8\"><title>Pose observations</title><p>Наблюдения отсутствуют.</p>"
    groups: dict[tuple[str, int], list[Observation]] = defaultdict(list)
    unconfirmed: list[Observation] = []
    for observation in observations:
        if observation.track_id is None:
            unconfirmed.append(observation)
        else:
            groups[(observation.session_id, observation.track_id)].append(observation)

    sessions = sorted({item.session_id for item in observations})
    first_observed_at = min(item.observed_at for item in observations)
    last_observed_at = max(item.observed_at for item in observations)
    period_events = [
        event for event in events if first_observed_at <= event.observed_at <= last_observed_at
    ]
    frames_with_candidates = sum(event.people > 0 for event in period_events)
    frames_without_candidates = sum(event.people == 0 for event in period_events)
    gaps: list[tuple[str, Observation, Observation, list[PoseLogEvent], str]] = []

    def collect_gaps(label: str, group: list[Observation]) -> None:
        """Собрать разрывы одного трека и их причины для отображения в таблице."""
        for previous, current in zip(group, group[1:]):
            interval = (current.observed_at - previous.observed_at).total_seconds()
            if interval <= gap_seconds:
                continue
            between = [event for event in events if previous.observed_at < event.observed_at < current.observed_at]
            reasons = Counter()
            for event in between:
                for rule, count in event.rule_rejections.items():
                    readable_rule = {
                        "MinimumKeypointSpanRule": "кандидаты отброшены правилом минимальной ширины",
                        "KeypointConfidenceRule": "кандидаты изменены правилом confidence keypoints",
                    }.get(rule, f"кандидаты отброшены правилом {rule}")
                    reasons[readable_rule] += count
                if event.filter_counts:
                    if event.filter_counts["span"]:
                        reasons["кандидаты отброшены правилом минимальной ширины"] += 1
                    if event.filter_counts["empty"]:
                        reasons["нет keypoints выше порога confidence"] += 1
                if event.raw_people == 0:
                    reasons["pose-модель не вернула кандидатов человека"] += 1
                elif event.raw_people is not None and event.people == 0:
                    reasons["все raw-кандидаты pose-модели отброшены правилами"] += 1
                elif event.raw_people is None and event.people == 0 and not event.rule_rejections:
                    reasons["pose-модель не вернула кандидатов человека"] += 1
            reason_text = ", ".join(f"{name}={count}" for name, count in sorted(reasons.items())) or "не найдена в журнале"
            gaps.append((label, previous, current, between, reason_text))

    # Потеря ID больше не является разрывом: ID даёт person detector. Считаем
    # только реальные паузы между соседними pose-тактами общего pipeline.
    collect_gaps("Пропуск обработки pose", period_events)

    observations_by_time: dict[datetime, list[Observation]] = defaultdict(list)
    for observation in observations:
        observations_by_time[observation.observed_at].append(observation)
    ml_by_time = {item.observed_at: item for item in ml_events}
    event_gap_labels: dict[datetime, list[str]] = defaultdict(list)
    gap_rows: list[str] = []
    for number, (label, previous, current, between, reason) in enumerate(gaps, start=1):
        no_candidates = sum(event.people == 0 for event in between)
        with_candidates = len(between) - no_candidates
        gap_name = f"Разрыв {number}: {label}"
        for event in between:
            event_gap_labels[event.observed_at].append(gap_name)
        midpoint = previous.observed_at + (current.observed_at - previous.observed_at) / 2
        closest_ml = closest_ml_event(midpoint, ml_events)
        ml_text = "нет данных" if closest_ml is None else (
            f"{format_local_time(closest_ml.observed_at)}, людей: {closest_ml.people}, "
            f"отклонение: {abs((closest_ml.observed_at - midpoint).total_seconds()):.3f} с"
        )
        gap_rows.append(
            f"<tr class=gap><td>{number}</td><td>{escape(label)}</td><td>{format_local_time(previous.observed_at)}</td>"
            f"<td>{format_local_time(current.observed_at)}</td><td>{(current.observed_at - previous.observed_at).total_seconds():.3f}</td>"
            f"<td>{len(between)}</td><td>{no_candidates}</td><td>{with_candidates}</td><td>{escape(reason)}</td><td>{escape(ml_text)}</td></tr>"
        )

    frame_rows: list[str] = []
    for number, event in enumerate(period_events, start=1):
        frame_observations = observations_by_time.get(event.observed_at, [])
        person_event = ml_by_time.get(event.observed_at)
        track_text = ", ".join(
            str(item.track_id) if item.track_id is not None else "нет ID"
            for item in frame_observations
        ) or "—"
        observation_text = ", ".join(str(item.sequence_number) for item in frame_observations) or "—"
        causes: list[str] = []
        fall_observations = [item for item in frame_observations if item.fall_detected]
        candidate_observations = [item for item in frame_observations if item.analysis_status == "candidate"]
        if fall_observations:
            row_class = "fall"
            causes.append("ПАДЕНИЕ: " + "; ".join(
                (f"голоса кандидата {item.candidate_votes}/{item.candidate_votes_required}; "
                 f"голоса подтверждения {item.confirmation_votes}/{item.confirmation_votes_required}; "
                 + ("; ".join(item.triggered_rules) or f"{item.fall_rule}: {item.fall_detail}"))
                for item in fall_observations
            ))
        elif candidate_observations:
            row_class = "fall-candidate"
            causes.append("КАНДИДАТ: " + "; ".join(
                (f"голоса кандидата {item.candidate_votes}/{item.candidate_votes_required}; "
                 f"подтверждение {item.confirmation_votes}/{item.confirmation_votes_required}; "
                 + ("; ".join(item.triggered_rules) or f"{item.fall_rule}: {item.fall_detail}"))
                for item in candidate_observations
            ))
        elif person_event is not None and person_event.people == 0:
            row_class = "no-candidate"
        elif event.people == 0:
            row_class = "no-candidate"
        elif frame_observations:
            row_class = "candidate"
        else:
            row_class = "candidate"
        if person_event is not None and person_event.people == 0:
            causes.append("person detector не нашёл человека")
        elif event.people == 0 and (
            event.raw_people == 0 or (event.raw_people is None and not event.rule_rejections)
        ):
            causes.append("person найден, pose keypoints не найдены")
        elif event.people == 0:
            causes.append("кандидаты отброшены фильтрами")
        if event.rejected_by_rules not in {"нет данных", "none"}:
            causes.append(event.rejected_by_rules)
        if event.filter_counts:
            if event.filter_counts["span"]:
                causes.append("не прошёл min span")
            if event.filter_counts["empty"]:
                causes.append("нет confident keypoints")
        frame_rows.append(
            f"<tr class=\"{row_class}\"><td>{number}</td><td>{format_local_time(event.observed_at)}</td>"
            f"<td>{event.people}</td><td>{escape(track_text)}</td><td>{escape(observation_text)}</td>"
            f"<td>{escape('; '.join(causes) or '—')}</td><td>{diagnostic_cell(event)}</td></tr>"
        )

    video_fragments = sorted({event.video_fragment for event in period_events if event.video_fragment})
    video_text = ", ".join(video_fragments) if video_fragments else "не найдено в agent.log"

    return f"""<!doctype html>
<html lang=\"ru\"><head><meta charset=\"utf-8\"><title>Pose observations — {escape(source_path.stem)}</title>
<style>
body {{ font: 14px/1.4 system-ui, sans-serif; margin: 24px; color: #1f2937; }} h1,h2 {{ margin-top: 28px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; }} th,td {{ border: 1px solid #cbd5e1; padding: 7px; text-align: left; vertical-align: top; }} th {{ background:#e2e8f0; position: sticky; top: 0; }}
.no-candidate td {{ background:#fee2e2; }} .candidate td {{ background:#ecfdf5; }} .gap td {{ background:#fef3c7; }} .fall-candidate td {{ background:#fef3c7; color:#78350f; font-weight:600; }} .fall td {{ background:#fecaca; color:#7f1d1d; font-weight:600; }}
.note {{ color:#475569; }} .summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; }} .card {{ background:#f8fafc; padding:10px; border-radius:6px; }}
</style></head><body>
<h1>Pose observations: {escape(source_path.name)}</h1>
<div class=\"summary\"><div class=\"card\">Видео<br><b>{escape(video_text)}</b></div><div class=\"card\">Сессия<br><b>{escape(', '.join(sessions))}</b></div><div class=\"card\">Pose-кадров<br><b>{len(period_events)}</b></div><div class=\"card\">С кандидатами / без<br><b>{frames_with_candidates} / {frames_without_candidates}</b></div><div class=\"card\">Observations<br><b>{len(observations)}</b>, без ID: {len(unconfirmed)}</div></div>
<h2>Последовательность pose-кадров</h2>
<table><thead><tr><th>Кадр №</th><th>Время</th><th>Найдено pose</th><th>Track ID</th><th>Observation №</th><th>Причина</th><th>Pose-диагностика</th></tr></thead><tbody>{''.join(frame_rows)}</tbody></table>
<h2>Пропуски обработки pose (порог &gt; {gap_seconds:.3f} с)</h2>
<p class=\"note\">Это реальные временные паузы между pose-тактами. Смена или потеря track ID не считается разрывом.</p>
<table><thead><tr><th>№</th><th>Группа</th><th>От</th><th>До</th><th>Длительность, с</th><th>Кадров внутри</th><th>Без кандидата</th><th>С кандидатом</th><th>Причины</th><th>Ближайшая обычная детекция</th></tr></thead><tbody>{''.join(gap_rows) or '<tr><td colspan=10>Разрывов не найдено.</td></tr>'}</tbody></table>
</body></html>\n"""


def main() -> None:
    """Подготовить отдельный отчёт для каждого JSONL во всём каталоге observations."""
    if CLEAR_PREVIOUS_RESULTS:
        clear_previous_results()
        print("Cleanup complete. Set CLEAR_PREVIOUS_RESULTS = False before creating reports.")
        return
    if TIME_GAP_SECONDS <= 0:
        raise ValueError("TIME_GAP_SECONDS must be positive")
    if not OBSERVATIONS_DIRECTORY.is_dir():
        raise FileNotFoundError(f"Pose observations directory does not exist: {OBSERVATIONS_DIRECTORY}")
    events, ml_events = load_agent_log(AGENT_LOG_PATH) if AGENT_LOG_PATH.is_file() else ([], [])
    observation_paths = sorted(OBSERVATIONS_DIRECTORY.rglob("*.jsonl"))
    if not observation_paths:
        print(f"No JSONL files found in {OBSERVATIONS_DIRECTORY}")
        return
    for observation_path in observation_paths:
        relative_path = observation_path.relative_to(OBSERVATIONS_DIRECTORY).with_suffix(".html")
        report_path = REPORTS_DIRECTORY / relative_path
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_report(load_observations(observation_path), events, ml_events, TIME_GAP_SECONDS, observation_path),
            encoding="utf-8",
        )
        print(f"Report written: {report_path}")
    print(f"Reports created: {len(observation_paths)}")


if __name__ == "__main__":
    main()
