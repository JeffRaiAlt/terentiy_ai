"""Серверный ML-конвейер: анализ JPEG и принятие решения о падении.

Цепочка вызовов в production выглядит так::

    worker.run() -> MlJobQueue.claim_next() -> ServerFrameAnalyzer.analyze()
        -> person/pose provider -> tracking -> правила падения
        -> analysis_json + JSONL-диагностика -> MlJobQueue.complete()

API-процесс сюда не входит и модели не загружает: он только принимает JPEG и
ставит ``MlJob`` в очередь. Поэтому тяжёлые зависимости импортируются внутри
конкретных адаптеров provider, а данный модуль создаётся только worker-процессом.
"""

from __future__ import annotations

import logging
import hashlib
import json
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from time import perf_counter
from typing import Any, Protocol

from terentiy_server.application.common import utc_iso
from terentiy_server.application.service_interfaces import MlDiagnosticService, MlWorkItem
from terentiy_server.config.settings import MlConfig
from terentiy_server.diagnostics.images import MlDebugImageWriter
from terentiy_server.diagnostics.sink import NullMlDiagnosticSink
from terentiy_server.domain.types import FallDecisionStatus
from terentiy_server.ml.fall_rules import AngularVelocityFallRule, FallRuleConfig, HipDownwardSpeedFallRule
from terentiy_server.ml.fall_rules.depthwise import DepthwiseFallRule
from terentiy_server.ml.frame_report import FrameReport, FrameRuleEvaluator, TrackFrameReport
from terentiy_server.ml.pose_rules import (AspectRatioPositionRule, BodyOrientationPositionRule, HeadAtHipRule,
                                           HipBelowBaselineRule, MinimumKeypointConfidenceRule,
                                           LowerBodyAtUpperBodyLevelRule, MinimumKeypointSpanRule, LyingPositionRule, TerminalBodyAngleRule,
                                           filter_keypoint_confidence)
from terentiy_server.ml.providers import PersonCandidate, PoseCandidate, ProviderKeypoint, create_person_detector, create_pose_detector
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation, PoseRule, RuleContext, RuleResult
from terentiy_server.ml.tracking import TrackingRecovery, recovery_evidence, unambiguous_recoveries
from terentiy_server.ml.pose_rules.geometry import body_axis_length
from terentiy_server.ml.pose_rules.quality import pose_suitability


LOGGER = logging.getLogger(__name__)


def _configuration_snapshot(config: MlConfig, rules: FallRuleConfig) -> dict[str, object]:
    """Собрать все настройки, влияющие на признаки и решение о падении."""
    return {
        "rules": asdict(rules),
        "pose": {
            "confidence_threshold": config.pose.confidence_threshold,
            "keypoint_confidence_threshold": config.pose.keypoint_confidence_threshold,
        },
        "tracking": {
            "history_seconds": config.tracking_history_seconds,
            "iou_threshold": config.tracking_iou_threshold,
            "recovery": asdict(TrackingRecovery.from_config(config)),
        },
        "disappearance": {
            "max_consecutive_pose_misses": config.tracking_max_consecutive_pose_misses,
        },
        "decision": {
            "fall_cooldown_seconds": config.fall_cooldown_seconds,
        },
    }


def _configuration_fingerprint(snapshot: dict[str, object]) -> str:
    """Вернуть стабильный короткий SHA-256 снимка конфигурации."""
    serialized = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


@dataclass
class _Track:
    """Внутреннее изменяемое состояние одного человека в потоке агента."""
    bbox_xyxy: tuple[float, float, float, float]
    missed: int
    observations: deque[PoseObservation]


@dataclass(frozen=True)
class _SelectedPose:
    person_index: int
    keypoints: tuple[Keypoint, ...]
    confidence: float
    crop_rotation_deg: int


@dataclass(frozen=True)
class TrackAssignment:
    track_id: int
    method: str
    seconds_since_previous_pose: float | None


@dataclass(frozen=True)
class PersonObservation:
    detection: PersonCandidate
    keypoints: tuple[Keypoint, ...]
    pose_confidence: float | None
    pose_crop_rotation_deg: int | None
    track: TrackAssignment | None


@dataclass(frozen=True)
class FrameExtraction:
    """Observations in detector order, before fall evaluation or serialization."""

    timestamp: datetime
    people: tuple[PersonObservation, ...]
    tracked_poses: list[PoseObservation]
    pose_diagnostics: dict[str, Any]
    tracking_diagnostics: list[dict[str, Any]]


class FrameTraceSink(Protocol):
    """Optional consumer of the observations and decisions used by the analyzer."""

    def record_analysis(self, item: MlWorkItem, extraction: FrameExtraction, fall: dict[str, Any]) -> None: ...

    def record_track_gap(self, item: MlWorkItem, track_id: int, missed: int, lost: bool) -> None: ...


class ServerFrameAnalyzer:
    """Локальный для worker конвейер ML и краткая история треков.

    Экземпляр создаётся один раз в ``worker.run`` и обслуживает много задач.
    ``_tracks`` разделён по ``agent_id``: позы разных камер никогда не участвуют
    в общей истории. Очередь выдаёт кадры одного агента последовательно одному
    worker через lease; это необходимо, поскольку состояние ниже пока не
    восстанавливается из БД после перезапуска процесса.
    """

    def __init__(
        self,
        config: MlConfig,
        diagnostics: MlDiagnosticService | None = None,
        debug_images: MlDebugImageWriter | None = None,
        *,
        trace_sink: FrameTraceSink | None = None,
    ) -> None:
        """Создать провайдеры и пустое состояние tracking.

        ``config`` задаёт веса, пороги, длительность истории и правила;
        ``diagnostics`` — внешний append-only sink. Если он не передан, анализ
        остаётся полностью рабочим, но не производит JSONL (удобно для юнит-тестов
        и встраивания в другой host).
        """
        self.config = config
        self.diagnostics = diagnostics or NullMlDiagnosticSink()
        self.debug_images = debug_images
        self._trace_sink = trace_sink
        self.rules = FallRuleConfig.from_file(config.rules_path)
        self._rule_config = _configuration_snapshot(config, self.rules)
        self._rule_config_fingerprint = _configuration_fingerprint(self._rule_config)
        self._candidate_rules = self._create_candidate_rules()
        self._confirmation_rules = self._create_confirmation_rules()
        self._quality_rules = (
            MinimumKeypointConfidenceRule(config.pose.keypoint_confidence_threshold),
            MinimumKeypointSpanRule(
                self.rules.keypoint_span_initial_pixels,
                self.rules.keypoint_span_tracked_pixels,
            ),
        )
        self._rule_evaluator = FrameRuleEvaluator(
            self._candidate_rules, self._confirmation_rules,
            config.pose.keypoint_confidence_threshold,
            self.rules.body_axis_minimum_length_ratio,
            self._quality_rules,
        )
        self._person_model = create_person_detector(config.person, config.device)
        self._pose_model = create_pose_detector(config.pose, config.device)
        self._next_track_id = 1
        self._tracks: dict[str, dict[int, _Track]] = defaultdict(dict)
        # Cooldown относится к одному наблюдаемому человеку, а не ко всей
        # камере: разные люди могут упасть одновременно или последовательно.
        self._last_fall_at: dict[tuple[str, int], datetime] = {}
        self._pending_candidates: dict[tuple[str, int], datetime] = {}
        self._candidate_baselines: dict[tuple[str, int], PoseObservation] = {}
        self._counterfactual_baselines: dict[tuple[str, int], PoseObservation] = {}
        self._confirmation_started_at: dict[tuple[str, int], datetime] = {}
        self._confirmation_last_observed_at: dict[tuple[str, int], datetime] = {}
        self._confirmation_unknown_since: dict[tuple[str, int], tuple[datetime, float]] = {}
        self._confirmation_continuity_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._disappeared_candidates: dict[str, list[int]] = defaultdict(list)
        # В virtual replay шкала rules может начаться заново после рестарта
        # агента. Это отдельное состояние от времени реального события.
        self._last_rule_time_by_agent: dict[str, datetime] = {}
        # Каждый virtual MP4 — самостоятельный диагностический фрагмент. Его
        # нельзя связывать track/cooldown с предыдущим файлом той же камеры.
        self._last_source_video_by_agent: dict[str, str] = {}

    def _create_candidate_rules(self) -> tuple[PoseRule, ...]:
        """Собрать включённые правила положения из декларативной конфигурации."""
        rules: list[PoseRule] = []
        if self.rules.orientation_enabled:
            rules.append(BodyOrientationPositionRule(
                self.rules.orientation_window_seconds,
                self.rules.orientation_terminal_angle,
                self.rules.orientation_total_change,
                self.rules.orientation_maximum_backward,
                weight=self.rules.orientation_weight,
            ))
        if self.rules.vertical_enabled:
            rules.append(HipDownwardSpeedFallRule(
                self.rules.vertical_minimum_speed, self.rules.vertical_comparison_interval_seconds,
                self.rules.vertical_comparison_tolerance_seconds, self.rules.vertical_maximum_current_to_reference_scale_ratio,
                weight=self.rules.vertical_weight,
            ))
        if self.rules.angular_enabled:
            rules.append(AngularVelocityFallRule(
                self.rules.angular_terminal_angle, self.rules.angular_measurement_window_seconds,
                self.rules.angular_minimum_speed, weight=self.rules.angular_weight,
            ))
        return tuple(rules)

    def _create_confirmation_rules(self) -> tuple[PoseRule, ...]:
        """Собрать включённые динамические правила падения."""
        rules: list[PoseRule] = []
        if self.rules.aspect_enabled:
            rules.append(AspectRatioPositionRule(self.rules.aspect_minimum_ratio, weight=self.rules.aspect_weight))
        rules.extend((
            TerminalBodyAngleRule(self.rules.orientation_terminal_angle, self.rules.terminal_body_angle_weight),
            HipBelowBaselineRule(self.rules.confirmation_hip_drop_body_heights, self.rules.hip_below_baseline_weight),
            HeadAtHipRule(self.rules.head_at_hip_weight),
            *(() if not self.rules.lower_body_enabled else (
                LowerBodyAtUpperBodyLevelRule(
                    self.rules.lower_body_maximum_below_upper_body_baseline_heights,
                    self.rules.lower_body_weight,
                ),
            )),
            LyingPositionRule(
                self.rules.aspect_minimum_ratio,
                self.rules.orientation_terminal_angle,
                self.rules.confirmation_hip_drop_body_heights,
                self.rules.aspect_enabled,
                self.rules.lower_body_enabled,
                self.rules.lower_body_maximum_below_upper_body_baseline_heights,
            ),
        ))
        return tuple(rules)

    def analyze(self, item: MlWorkItem, jpeg: bytes) -> tuple[dict[str, Any], bool]:
        """Обработать один JPEG из очереди и вернуть JSON для БД и флаг падения.

        ``item`` несёт контекст очереди (агент, кадр, timestamp, попытка,
        storage key), ``jpeg`` — уже прочитанные байты медиа. Метод не пишет в
        БД: worker передаёт результат в ``MlJobQueue.complete`` только после
        успешного завершения всех шагов. Это не смешивает ML с транзакциями.
        """
        started = perf_counter()
        # OpenCV возвращает BGR-массив; все нынешние provider адаптеры принимают
        # именно его и сами выполняют нужную для модели нормализацию/RGB-конверсию.
        image = self._decode_jpeg(jpeg)
        LOGGER.info("Frame decoded | frame_id=%s", item.frame_id)
        extraction = self.extract_frame(item, image)
        # Cooldown — продуктовая защита от дубликатов событий. Он должен идти
        # по реальному времени захвата кадра, а не по времени внутри MP4,
        # которое используется только для физических скоростей pose-правил.
        fall = self._detect_fall(item.agent_id, item.captured_at, extraction.tracked_poses, extraction.timestamp)
        LOGGER.info("Fall rules completed | frame_id=%s", item.frame_id)
        # Формат результата для обработки, временной контрольной точки и события
        # падения. В завершённом кадре полный результат повторно не сохраняется.
        # Округление уменьшает размер JSON, не меняя точности, нужной правилам:
        # правила уже вычислены по исходным float до этой сериализации.
        analysis = {
            "captured_at": utc_iso(item.captured_at),
            "ml": {
                "person_model": self.config.person.weights.name,
                "pose_model": self.config.pose.weights.name,
                "person_provider": self._person_model.name,
                "pose_provider": self._pose_model.name,
            },
            "people": self._people_json([person.detection for person in extraction.people]),
            "poses": [self._observation_json(observation) for observation in extraction.tracked_poses],
            "pose_diagnostics": extraction.pose_diagnostics,
            "tracking": extraction.tracking_diagnostics,
            "rule_configuration": {"fingerprint": self._rule_config_fingerprint, "values": self._rule_config},
            "fall": fall,
            "processing_time_ms": round((perf_counter() - started) * 1000, 3),
        }
        if self._trace_sink is not None:
            self._trace_sink.record_analysis(item, extraction, fall)
        # Visual evidence is intentionally best-effort and opt-in.  It uses the
        # already decoded image and the final, tracked analysis, therefore it
        # cannot affect inference, rules or the durable queue result.
        debug_images = (
            self.debug_images.save(
                image,
                source_jpeg=jpeg,
                captured_at=item.captured_at,
                frame_id=item.frame_id,
                analysis=analysis,
            )
            if self.debug_images is not None
            else None
        )
        # JSONL содержит полный вход для отчёта, в том числе storage_key. Сам JPEG
        # не дублируем: отчёт строит ссылку на уже сохранённый media asset.
        self.diagnostics.append("ml_analysis", {
            "job_id": item.job_id,
            "frame_id": item.frame_id,
            "agent_id": item.agent_id,
            "camera_id": item.camera_id,
            "captured_at": utc_iso(item.captured_at),
            "media_id": item.media_id,
            "storage_key": item.storage_key,
            "source_video_name": item.source_video_name,
            "source_video_started_at_seconds": item.source_video_started_at_seconds,
            "source_video_ended_at_seconds": item.source_video_ended_at_seconds,
            "source_video_offset_seconds": item.source_video_offset_seconds,
            "attempt": item.attempt,
            "fall_detected": bool(fall["detected"]),
            "debug_source_image_path": debug_images["source"] if debug_images else None,
            "debug_image_path": debug_images["analysis"] if debug_images else None,
            "analysis": analysis,
        })
        return analysis, bool(fall["detected"])

    def extract_frame(self, item: MlWorkItem, image: Any) -> FrameExtraction:
        """Extract observations from a decoded BGR frame in stream order."""
        people = self._person_model.detect(image)
        LOGGER.info("Person detection completed | frame_id=%s", item.frame_id)
        timestamp = self._rule_time(item)
        self._reset_changed_virtual_source(item)
        self._reset_rewound_agent_timeline(item.agent_id, timestamp)
        selected, pose_diagnostics = self._select_poses(image, people, item.agent_id, timestamp)
        LOGGER.info("Pose detection completed | frame_id=%s", item.frame_id)
        poses = [(people[pose.person_index].bbox_xyxy, pose.keypoints) for pose in selected]
        pose_boxes = {bbox for bbox, _ in poses}
        # Preserve the tracker's input order and bbox exclusion rule.
        person_only = [index for index, person in enumerate(people) if person.bbox_xyxy not in pose_boxes]
        tracked_poses, assignments = self._track_observations(
            item, poses, [people[index].bbox_xyxy for index in person_only], has_people=bool(people),
        )
        LOGGER.info("Tracking completed | frame_id=%s", item.frame_id)
        tracking_order = [pose.person_index for pose in selected] + person_only
        tracks_by_person = {tracking_order[index]: track for index, track in assignments.items()}
        poses_by_person = {pose.person_index: pose for pose in selected}
        observations = []
        for index, person in enumerate(people):
            pose = poses_by_person.get(index)
            observations.append(PersonObservation(
                detection=person,
                keypoints=pose.keypoints if pose is not None else (),
                pose_confidence=pose.confidence if pose is not None else None,
                pose_crop_rotation_deg=pose.crop_rotation_deg if pose is not None else None,
                track=tracks_by_person.get(index),
            ))
        return FrameExtraction(
            timestamp, tuple(observations), tracked_poses, pose_diagnostics, self._tracking_diagnostics,
        )

    @staticmethod
    def _decode_jpeg(content: bytes) -> Any:
        """Преобразовать байты media asset в BGR ndarray OpenCV.

        ``np.frombuffer`` не копирует байты JPEG, а ``imdecode`` проверяет
        фактическую декодируемость файла. Проверки сигнатуры на API недостаточно:
        файл может начинаться с FF D8 и всё же быть повреждённым.
        """
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("ML worker needs opencv-python and numpy") from error
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("Queued media is not a decodable JPEG")
        return image

    @staticmethod
    def _people_json(people: list[PersonCandidate]) -> list[dict[str, Any]]:
        """Подготовить компактный диагностический JSON найденных людей."""
        return [{"bbox_xyxy": [round(value, 2) for value in item.bbox_xyxy], "confidence": round(item.confidence, 4)} for item in people]

    def _detect_poses(
        self, image: Any, people: list[PersonCandidate], agent_id: str | None = None,
        rule_at: datetime | None = None,
    ) -> tuple[list[tuple[tuple[float, float, float, float], tuple[Keypoint, ...]]], dict[str, Any]]:
        selected, diagnostics = self._select_poses(image, people, agent_id, rule_at)
        return [(people[pose.person_index].bbox_xyxy, pose.keypoints) for pose in selected], diagnostics

    def _select_poses(
        self, image: Any, people: list[PersonCandidate], agent_id: str | None = None,
        rule_at: datetime | None = None,
    ) -> tuple[list[_SelectedPose], dict[str, Any]]:
        """Запустить pose внутри bbox каждого человека и вернуть общие координаты.

        Top-down путь сохраняет прежнее поведение edge-агента: расширенный crop
        повышает детализацию лежащей фигуры. Пустой или непригодный результат
        повторяется после поворота crop на 90°. Bbox person detector-а остаётся bbox для tracker-а,
        поэтому смена pose-provider не дестабилизирует track_id.
        """
        result: list[_SelectedPose] = []
        raw_candidates, rejected_by_rule = 0, {
            "MinimumKeypointSpanRule.initial": 0,
            "MinimumKeypointSpanRule.tracked": 0,
        }
        attempts = []
        axis_ratio = getattr(self.rules, "body_axis_minimum_length_ratio", 0.15)
        scale_limit = getattr(self.rules, "vertical_maximum_current_to_reference_scale_ratio", 2.0)
        for person_index, person in enumerate(people):
            crop, left, top = self._crop_person(image, person.bbox_xyxy)
            if crop is None:
                continue
            minimum_span, span_rule_name = self._keypoint_span_threshold(agent_id, person.bbox_xyxy)
            reference_axis = None
            tracks = self._tracks.get(agent_id, {}) if agent_id is not None else {}
            reference_tracks = [track for track in tracks.values() if track.observations
                                and rule_at is not None
                                and 0 < (rule_at - track.observations[-1].captured_at).total_seconds() <= TrackingRecovery.from_config(self.config).max_gap_seconds
                                and self._iou(track.bbox_xyxy, person.bbox_xyxy) >= self.config.tracking_iou_threshold]
            if reference_tracks:
                previous = max(reference_tracks, key=lambda track: self._iou(track.bbox_xyxy, person.bbox_xyxy)).observations[-1]
                reference_axis = body_axis_length(previous, self.config.pose.keypoint_confidence_threshold, axis_ratio)
            evaluated = []
            person_attempts = []
            for rotated in (False, True):
                if rotated:
                    import cv2
                    input_image = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                else:
                    input_image = crop
                candidates = self._pose_model.detect(input_image)
                raw_candidates += len(candidates)
                usable_count = 0
                pass_results = []
                for candidate in candidates:
                    filtered = filter_keypoint_confidence(candidate, self.config.pose.keypoint_confidence_threshold)
                    # Assess both attempts in source coordinates, not rotated crop coordinates.
                    restored = tuple(self._restore_keypoint(p, left, top, crop.shape[0], rotated) for p in filtered.keypoints)
                    global_candidate = PoseCandidate(None, candidate.confidence, tuple(
                        ProviderKeypoint(p.name, p.x, p.y, p.confidence) for p in restored))
                    quality = pose_suitability(global_candidate, minimum_span,
                                              (person.bbox_xyxy[3] - person.bbox_xyxy[1]) * axis_ratio,
                                              reference_axis, scale_limit)
                    pass_results.append(quality)
                    if quality.rejection:
                        name = span_rule_name if quality.rejection == "minimum_keypoint_span" else quality.rejection
                        rejected_by_rule[name] = rejected_by_rule.get(name, 0) + 1
                    else:
                        usable_count += 1
                        evaluated.append((quality.rank, _SelectedPose(
                            person_index, restored, candidate.confidence, 90 if rotated else 0,
                        )))
                best = max(pass_results, key=lambda quality: (quality.rejection is None, quality.rank), default=None)
                person_attempts.append({"orientation": "rotated_90" if rotated else "original",
                                        "raw_candidates": len(candidates), "usable_candidates": usable_count,
                                        "retry_reasons": list(best.retry_reasons) if best else ["no_pose"]})
                if not rotated and best is not None and best.rejection is None and not best.retry_reasons:
                    break
            if not evaluated:
                attempts.append({"person_index": person_index, "selected": None, "attempts": person_attempts})
                continue
            # max is stable: an equally usable rotated result never replaces the original.
            _, selected = max(evaluated, key=lambda entry: entry[0])
            result.append(selected)
            attempts.append({"person_index": person_index,
                             "selected": "rotated_90" if selected.crop_rotation_deg else "original",
                             "attempts": person_attempts})
        rejected = {name: count for name, count in rejected_by_rule.items() if count}
        return result, {"raw_candidates": raw_candidates, "accepted_candidates": len(result),
                        "rejected_by_rule": rejected, "attempts": attempts}

    def _keypoint_span_threshold(
        self, agent_id: str | None, bbox: tuple[float, float, float, float],
    ) -> tuple[float, str]:
        """Выбрать строгий или удерживающий порог по истории bbox этого агента."""
        tracks = self._tracks.get(agent_id, {}) if agent_id is not None else {}
        if any(self._iou(track.bbox_xyxy, bbox) >= self.config.tracking_iou_threshold for track in tracks.values()):
            return self.rules.keypoint_span_tracked_pixels, "MinimumKeypointSpanRule.tracked"
        return self.rules.keypoint_span_initial_pixels, "MinimumKeypointSpanRule.initial"

    def _crop_person(self, image: Any, bbox: tuple[float, float, float, float]) -> tuple[Any | None, int, int]:
        """Вырезать bbox с настраиваемым запасом, не выходя за границы JPEG."""
        height, width = image.shape[:2]
        x1, y1, x2, y2 = bbox
        margin = self.config.pose.top_down_crop_margin_ratio
        left, top = max(0, int(x1 - (x2 - x1) * margin)), max(0, int(y1 - (y2 - y1) * margin))
        right, bottom = min(width, int(x2 + (x2 - x1) * margin)), min(height, int(y2 + (y2 - y1) * margin))
        return (None, left, top) if right <= left or bottom <= top else (image[top:bottom, left:right], left, top)

    @staticmethod
    def _restore_keypoint(point: ProviderKeypoint, left: int, top: int, crop_height: int, rotated: bool) -> Keypoint:
        """Перевести keypoint crop/повёрнутого crop обратно в координаты JPEG."""
        return Keypoint(
            point.name,
            (point.y if rotated else point.x) + left,
            ((crop_height - 1 - point.x) if rotated else point.y) + top,
            point.confidence,
        )

    @staticmethod
    def _bbox_from_keypoints(candidate: PoseCandidate) -> tuple[float, float, float, float] | None:
        """Построить минимальный bbox по точкам, если provider не выдал bbox."""
        if not candidate.keypoints:
            return None
        xs, ys = [item.x for item in candidate.keypoints], [item.y for item in candidate.keypoints]
        return min(xs), min(ys), max(xs), max(ys)

    def _build_observations(
        self, item: MlWorkItem,
        poses: list[tuple[tuple[float, float, float, float], tuple[Keypoint, ...]]],
        people: list[PersonCandidate] | None = None,
    ) -> list[PoseObservation]:
        """Связать pose текущего JPEG с track-ами данного агента.

        Сначала связываем bbox по IoU, затем восстанавливаем однозначные
        недавние треки по положению и torso keypoints. Person без pose также
        участвует в сопоставлении один-к-одному, но не создаёт observation.
        """
        # Pose строится внутри person bbox и сохраняет этот bbox без изменения.
        # Оставляем только людей, для которых pose в текущем кадре не получена:
        # такой bbox удерживает track, но не создаёт новую pose-observation.
        pose_boxes = {bbox for bbox, _ in poses}
        people_without_pose = [
            person.bbox_xyxy for person in (people or [])
            if person.bbox_xyxy not in pose_boxes
        ]
        observations, _ = self._track_observations(item, poses, people_without_pose, has_people=bool(people))
        return observations

    def _track_observations(
        self, item: MlWorkItem,
        poses: list[tuple[tuple[float, float, float, float], tuple[Keypoint, ...]]],
        people_without_pose: list[tuple[float, float, float, float]],
        *, has_people: bool,
    ) -> tuple[list[PoseObservation], dict[int, TrackAssignment]]:
        rule_at = self._rule_time(item)
        self._reset_rewound_agent_timeline(item.agent_id, rule_at)
        tracks = self._tracks[item.agent_id]
        detections = poses + [(bbox, ()) for bbox in people_without_pose]
        unmatched = set(range(len(detections)))
        assignments: dict[int, int] = {}
        methods: dict[int, str] = {}
        recovery_details: dict[int, dict[str, float]] = {}
        # Сначала рассматриваем наиболее похожие bbox, чтобы один хороший матч
        # не был вытеснен несколькими более слабыми совпадениями.
        candidates = sorted(
            (
                (self._iou(track.bbox_xyxy, detections[index][0]), track_id, index)
                for track_id, track in tracks.items()
                for index in unmatched
            ),
            reverse=True,
        )
        used_tracks: set[int] = set()
        for iou, track_id, index in candidates:
            if iou < self.config.tracking_iou_threshold or track_id in used_tracks or index not in unmatched:
                continue
            assignments[index] = track_id
            methods[index] = "iou"
            used_tracks.add(track_id)
            unmatched.remove(index)
        policy = TrackingRecovery.from_config(self.config)
        confidence = getattr(getattr(self.config, "pose", None), "keypoint_confidence_threshold", 0.5)
        recovery_pairs = {}
        for track_id, track in tracks.items():
            previous = track.observations[-1] if track.observations else None
            for index, (bbox, keypoints) in enumerate(detections):
                evidence = recovery_evidence(previous, bbox, keypoints, rule_at, confidence, policy)
                if evidence is not None:
                    recovery_pairs[track_id, index] = evidence
        for track_id, index in unambiguous_recoveries(recovery_pairs, policy.ambiguity_margin):
            if track_id in used_tracks or index not in unmatched:
                continue
            assignments[index] = track_id
            methods[index] = "pose_recovery"
            recovery_details[index] = recovery_pairs[track_id, index]
            used_tracks.add(track_id)
            unmatched.remove(index)
        # A person-only match keeps the identity alive without inventing pose
        # points or extending any confirmation timer.
        for index, track_id in assignments.items():
            if index >= len(poses):
                tracks[track_id].bbox_xyxy = detections[index][0]
                tracks[track_id].missed = 0
        trace_sink = getattr(self, "_trace_sink", None)
        for track_id, track in list(tracks.items()):
            if track_id not in used_tracks:
                track.missed += 1
                lost = track.missed > self.config.tracking_max_consecutive_pose_misses
                if trace_sink is not None:
                    trace_sink.record_track_gap(item, track_id, track.missed, lost)
                if lost:
                    pending = getattr(self, "_pending_candidates", {})
                    candidate_key = (item.agent_id, track_id)
                    expires_at = pending.get(candidate_key)
                    # Исчезновение подтверждает падение только при пустом кадре.
                    # Иначе это может быть потеря/смена track_id той же видимой
                    # персоны (либо уход одного человека при наличии другого),
                    # но не доказательство лежания на полу.
                    if expires_at is not None and rule_at <= expires_at and not has_people:
                        if not hasattr(self, "_disappeared_candidates"):
                            self._disappeared_candidates = defaultdict(list)
                        self._disappeared_candidates[item.agent_id].append(track_id)
                    pending.pop(candidate_key, None)
                    getattr(self, "_candidate_baselines", {}).pop(candidate_key, None)
                    getattr(self, "_counterfactual_baselines", {}).pop(candidate_key, None)
                    confirmation_started_at = getattr(self, "_confirmation_started_at", {}).pop(candidate_key, None)
                    last_confirmation_at = getattr(self, "_confirmation_last_observed_at", {}).pop(candidate_key, None)
                    if confirmation_started_at is not None and not (
                        expires_at is not None and rule_at <= expires_at and not has_people
                    ):
                        if not hasattr(self, "_confirmation_continuity_events"):
                            self._confirmation_continuity_events = defaultdict(list)
                        last_observed_at = last_confirmation_at or (track.observations[-1].captured_at if track.observations else rule_at)
                        self._confirmation_continuity_events[item.agent_id].append({
                            "track_id": track_id,
                            "reason": "track_lost",
                            "missing_gap_seconds": max(0.0, (rule_at - last_observed_at).total_seconds()),
                        })
                    del tracks[track_id]
        observations: list[PoseObservation] = []
        track_assignments: dict[int, TrackAssignment] = {}
        self._tracking_diagnostics = []
        # History ограничена временем, а не числом кадров: частота камеры может
        # меняться, но физический интервал правила должен остаться постоянным.
        cutoff = rule_at - timedelta(seconds=self.config.tracking_history_seconds)
        for index, (bbox, keypoints) in enumerate(poses):
            track_id = assignments.get(index)
            if track_id is None:
                track_id, self._next_track_id = self._next_track_id, self._next_track_id + 1
                tracks[track_id] = _Track(bbox, 0, deque())
                methods[index] = "new_track"
            track = tracks[track_id]
            track.bbox_xyxy, track.missed = bbox, 0
            observation = PoseObservation(rule_at, track_id, bbox, keypoints)
            previous_pose = track.observations[-1] if track.observations else None
            track_assignments[index] = TrackAssignment(
                track_id, methods[index],
                (rule_at - previous_pose.captured_at).total_seconds() if previous_pose is not None else None,
            )
            while track.observations and track.observations[0].captured_at < cutoff:
                track.observations.popleft()
            track.observations.append(observation)
            observations.append(observation)
            self._tracking_diagnostics.append({
                "track_id": track_id, "method": methods[index],
                **recovery_details.get(index, {}),
            })
        for index, track_id in assignments.items():
            if index >= len(poses):
                history = tracks[track_id].observations
                track_assignments[index] = TrackAssignment(
                    track_id, methods[index],
                    (rule_at - history[-1].captured_at).total_seconds() if history else None,
                )
                self._tracking_diagnostics.append({
                    "track_id": track_id, "method": methods[index], "pose_missing": True,
                    **recovery_details.get(index, {}),
                })
        return observations, track_assignments

    def _reset_rewound_agent_timeline(self, agent_id: str, rule_at: datetime) -> None:
        """Начать новую virtual-сессию, если её шкала времени пошла назад.

        Restart агента создаёт новую шкалу MP4 с нуля, хотя worker продолжает
        жить и помнить старые track/cooldown. Смешивать две такие сессии нельзя:
        история ломает скоростные правила, а cooldown способен подавить первое
        новое падение. Для реальной камеры это также безопасная реакция на
        откат часов камеры.
        """
        previous = self._last_rule_time_by_agent.get(agent_id)
        if previous is not None and rule_at < previous:
            LOGGER.info(
                "Pose rule timeline rewound; resetting agent tracking state | "
                "agent_id=%s | previous=%s | current=%s",
                agent_id, utc_iso(previous), utc_iso(rule_at),
            )
            self._reset_agent_tracking_state(agent_id)
        self._last_rule_time_by_agent[agent_id] = rule_at

    def _reset_changed_virtual_source(self, item: MlWorkItem) -> None:
        """Сбросить состояние при переходе на другой virtual MP4.

        ``source_video_name`` передаёт только virtual camera. Обычный RTSP
        поток не содержит этого поля, поэтому его непрерывный tracking не
        меняется. Смена имени означает независимый диагностический фрагмент:
        перенос cooldown мог бы скрыть первое падение в новом файле.
        """
        source_name = item.source_video_name
        if not source_name:
            return
        previous = getattr(self, "_last_source_video_by_agent", {}).get(item.agent_id)
        if previous is not None and previous != source_name:
            LOGGER.info(
                "Virtual source changed; resetting agent tracking state | agent_id=%s | previous=%s | current=%s",
                item.agent_id, previous, source_name,
            )
            self._reset_agent_tracking_state(item.agent_id)
        self._last_source_video_by_agent[item.agent_id] = source_name

    def _reset_agent_tracking_state(self, agent_id: str) -> None:
        """Удалить состояние track, кандидатов и cooldown одного агента."""
        self._tracks[agent_id].clear()
        for key in [key for key in self._last_fall_at if key[0] == agent_id]:
            del self._last_fall_at[key]
        if hasattr(self, "_pending_candidates"):
            self._pending_candidates = {
                key: expires_at for key, expires_at in self._pending_candidates.items()
                if key[0] != agent_id
            }
        if hasattr(self, "_candidate_baselines"):
            self._candidate_baselines = {
                key: baseline for key, baseline in self._candidate_baselines.items()
                if key[0] != agent_id
            }
        if hasattr(self, "_counterfactual_baselines"):
            self._counterfactual_baselines = {
                key: baseline for key, baseline in self._counterfactual_baselines.items()
                if key[0] != agent_id
            }
        if hasattr(self, "_confirmation_started_at"):
            self._confirmation_started_at = {
                key: started_at for key, started_at in self._confirmation_started_at.items()
                if key[0] != agent_id
            }
        if hasattr(self, "_confirmation_last_observed_at"):
            self._confirmation_last_observed_at = {
                key: observed_at for key, observed_at in self._confirmation_last_observed_at.items()
                if key[0] != agent_id
            }
        if hasattr(self, "_confirmation_unknown_since"):
            self._confirmation_unknown_since = {
                key: value for key, value in self._confirmation_unknown_since.items() if key[0] != agent_id
            }
        if hasattr(self, "_confirmation_continuity_events"):
            self._confirmation_continuity_events.pop(agent_id, None)
        if hasattr(self, "_disappeared_candidates"):
            self._disappeared_candidates.pop(agent_id, None)

    @staticmethod
    def _rule_time(item: MlWorkItem) -> datetime:
        """Вернуть физическую шкалу времени для history и скоростных правил.

        В production ``captured_at`` — время камеры, его достаточно. Virtual
        replay иной: agent читает MP4 в темпе своей локальной очереди, который
        зависит от ``video_buffer.fps``, JPEG/upload и нагрузки worker-а. Это
        время не является временем события в видео. Использование его в
        ``vertical_speed`` уже приводило к нерепродуцируемому результату:
        старый fall-03 подтвердился на паре через ~0.52 s, а новая более частая
        выборка сравнила только последние ~0.16 s исходного MP4.

        Для virtual frames агент передаёт непрерывную временную ось фрагментов:
        ``source_video_started_at_seconds + source_video_offset_seconds``.
        Привязываем её к UTC epoch только как удобный тип datetime; это значение
        используется исключительно внутри tracker/rules. Время event и UI
        остаётся исходным ``item.captured_at``. Если metadata нет или некорректна,
        безопасно сохраняется production-поведение.
        """
        start, offset = item.source_video_started_at_seconds, item.source_video_offset_seconds
        if isinstance(start, (int, float)) and isinstance(offset, (int, float)):
            timeline = float(start) + float(offset)
            if timeline >= 0 and timeline < 10**9:
                return datetime.fromtimestamp(timeline, tz=timezone.utc)
        return item.captured_at

    def _detect_fall(
        self, agent_id: str, event_at: datetime, observations: list[PoseObservation],
        rule_at: datetime | None = None,
    ) -> dict[str, Any]:
        """Применить двухступенчатые правила к новым observations кадра.

        Сначала вычисляются и сохраняются результаты всех track-ов кадра. Затем
        выбирается одно итоговое решение для ``FallEvent`` и команды клипа:
        confirmed имеет приоритет над cooldown, cooldown — над candidate.
        Остальные track-решения остаются в ``track_reports`` и не теряются.
        """
        rule_at = rule_at or event_at
        if not hasattr(self, "_confirmation_unknown_since"):
            self._confirmation_unknown_since = {}
        for key in list(self._confirmation_unknown_since):
            if key not in self._confirmation_started_at:
                self._confirmation_unknown_since.pop(key, None)
        track_reports: list[TrackFrameReport] = []
        decisions: list[tuple[int, dict[str, Any], tuple[str, int] | None]] = []
        observed_track_ids = {observation.track_id for observation in observations}
        for event in getattr(self, "_confirmation_continuity_events", {}).pop(agent_id, []):
            track_reports.append(TrackFrameReport(
                int(event["track_id"]), 0.0, 0.0, (), status=FallDecisionStatus.NOT_CANDIDATE,
                confirmation_reset_reason=str(event["reason"]),
                confirmation_missing_gap_seconds=float(event["missing_gap_seconds"]),
                confirmation_required_duration_seconds=self.rules.confirmation_minimum_duration_seconds,
            ))
        for key in list(getattr(self, "_confirmation_started_at", {})):
            if key[0] == agent_id and key[1] not in observed_track_ids:
                last_observed_at = getattr(self, "_confirmation_last_observed_at", {}).get(key, rule_at)
                missing_gap = max(0.0, (rule_at - last_observed_at).total_seconds())
                started_at = self._confirmation_started_at[key]
                if missing_gap > self.rules.confirmation_max_missing_observation_seconds:
                    self._confirmation_started_at.pop(key, None)
                    getattr(self, "_confirmation_last_observed_at", {}).pop(key, None)
                    track_reports.append(TrackFrameReport(
                        key[1], 0.0, 0.0, (), status=FallDecisionStatus.CANDIDATE,
                        candidate_active=True,
                        confirmation_reset_reason="missing_observation_timeout",
                        confirmation_missing_gap_seconds=missing_gap,
                        confirmation_required_duration_seconds=self.rules.confirmation_minimum_duration_seconds,
                    ))
                else:
                    track_reports.append(TrackFrameReport(
                        key[1], 0.0, 0.0, (), status=FallDecisionStatus.CANDIDATE,
                        candidate_active=True, confirmation_started_at=started_at,
                        confirmation_duration_seconds=max(0.0, (rule_at - started_at).total_seconds()),
                        confirmation_required_duration_seconds=self.rules.confirmation_minimum_duration_seconds,
                        confirmation_wait_reason="missing_observation",
                        confirmation_missing_gap_seconds=missing_gap,
                    ))

        for track_id in getattr(self, "_disappeared_candidates", {}).pop(agent_id, []):
            disappearance_score = self.rules.track_disappearance_weight
            result = RuleResult("track_disappearance", "confirmation", 1.0, "boolean", 1.0,
                                True, 0.0, 1.0, disappearance_score, None,
                                {"max_consecutive_pose_misses": self.config.tracking_max_consecutive_pose_misses})
            cooldown_key = (agent_id, track_id)
            last_fall_at = self._last_fall_at.get(cooldown_key)
            elapsed = event_at - last_fall_at if last_fall_at else None
            in_cooldown = (
                elapsed is not None
                and timedelta() <= elapsed < timedelta(seconds=self.config.fall_cooldown_seconds)
            )
            status = FallDecisionStatus.COOLDOWN if in_cooldown else FallDecisionStatus.FALL_CONFIRMED
            track_report = TrackFrameReport(
                track_id, self.rules.minimum_candidate_score, disappearance_score, (result,), status=status,
                candidate_active=True,
                minimum_candidate_score=self.rules.minimum_candidate_score,
                minimum_confirmation_score=self.rules.minimum_confirmation_score,
                confirmation_required_duration_seconds=self.rules.confirmation_minimum_duration_seconds,
            )
            track_reports.append(track_report)
            decisions.append((
                2 if in_cooldown else 3,
                {
                    "detected": not in_cooldown,
                    "status": status,
                    "track_id": track_id,
                    "candidate_score": self.rules.minimum_candidate_score,
                    "candidate_score_required": self.rules.minimum_candidate_score,
                    "confirmation_score": disappearance_score,
                    "confirmation_score_required": self.rules.minimum_confirmation_score,
                    "confirmation_duration_seconds": 0.0,
                    "confirmation_duration_required_seconds": self.rules.confirmation_minimum_duration_seconds,
                    "rule_results": [result.to_dict() for result in track_report.rule_results],
                },
                None if in_cooldown else cooldown_key,
            ))

        for observation in observations:
            track = self._tracks[agent_id][observation.track_id]
            history = tuple(track.observations)
            candidate_key = (agent_id, observation.track_id)
            pending_until = self._pending_candidates.get(candidate_key)
            candidate_was_pending = pending_until is not None and observation.captured_at <= pending_until
            if not candidate_was_pending:
                self._confirmation_unknown_since.pop(candidate_key, None)
            if pending_until is not None and not candidate_was_pending:
                self._pending_candidates.pop(candidate_key, None)
                self._candidate_baselines.pop(candidate_key, None)
                self._confirmation_started_at.pop(candidate_key, None)
                getattr(self, "_confirmation_last_observed_at", {}).pop(candidate_key, None)
                pending_until = None
            prospective_baseline = next(
                (item for item in reversed(history) if item.captured_at < observation.captured_at),
                None,
            )
            if not hasattr(self, "_counterfactual_baselines"):
                self._counterfactual_baselines = {}
            counterfactual_baseline = self._counterfactual_baselines.setdefault(candidate_key, observation)
            evaluated = self._rule_evaluator.evaluate_candidate(observation, history)
            candidate_score = evaluated.candidate_score
            candidate_started_now = candidate_score >= self.rules.minimum_candidate_score
            if candidate_started_now:
                pending_until = observation.captured_at + timedelta(seconds=self.rules.candidate_timeout_seconds)
                self._pending_candidates[candidate_key] = pending_until
                if prospective_baseline is not None:
                    self._candidate_baselines.setdefault(candidate_key, prospective_baseline)
            candidate_active = candidate_started_now or candidate_was_pending
            baseline = self._candidate_baselines.get(candidate_key) if candidate_active else None
            confirmation_results = self._rule_evaluator.evaluate_confirmation(
                observation, history, baseline,
            )
            # Shadow-mode: тот же набор confirmation-признаков с baseline,
            # который фиксируется для track до динамики. Это не участвует в
            # state machine и показывает риск веток на кадрах без candidate.
            counterfactual_results = tuple(
                replace(result, rule=f"counterfactual_{result.rule}")
                for result in self._rule_evaluator.evaluate_confirmation(
                    observation, history, counterfactual_baseline,
                )
            )
            evaluated = self._rule_evaluator.complete(evaluated, confirmation_results)
            confirmation_score = evaluated.confirmation_score
            confirmation_started_at = self._confirmation_started_at.get(candidate_key)
            confirmation_duration = 0.0
            failed_gap = 0.0
            lying_position_result = next(
                (result for result in confirmation_results if result.rule == "lying_position"), None,
            )
            # Быстрое движение и горизонтальная ось бывают при наклоне стоящего
            # человека. Поэтому confirmation требует явного признака лежачей
            # позы: горизонтального bbox либо горизонтальной оси с опущенным тазом.
            lying_position_passed = (
                lying_position_result is None or lying_position_result.passed
            )
            lying_unknown = lying_position_result is not None and lying_position_result.value is None
            possible_confirmation_score = confirmation_score + sum(
                result.weight for result in confirmation_results if result.value is None
            )
            score_unknown = (
                lying_position_passed and confirmation_score < self.rules.minimum_confirmation_score
                and possible_confirmation_score >= self.rules.minimum_confirmation_score
            )
            evidence_unknown = lying_unknown or score_unknown
            unknown_limit = (self.rules.confirmation_max_missing_observation_seconds if lying_unknown
                             else self.rules.confirmation_max_failed_confirmation_gap_seconds)
            confirmation_score_passed = (
                candidate_active
                and lying_position_passed
                and confirmation_score >= self.rules.minimum_confirmation_score
            )
            if confirmation_score_passed:
                unknown_since = self._confirmation_unknown_since.pop(candidate_key, None)
                if unknown_since is not None and (observation.captured_at - unknown_since[0]).total_seconds() > unknown_since[1]:
                    confirmation_started_at = None
                if confirmation_started_at is None:
                    confirmation_started_at = observation.captured_at
                    self._confirmation_started_at[candidate_key] = confirmation_started_at
                if not hasattr(self, "_confirmation_last_observed_at"):
                    self._confirmation_last_observed_at = {}
                self._confirmation_last_observed_at[candidate_key] = observation.captured_at
                confirmation_duration = max(
                    0.0,
                    (observation.captured_at - confirmation_started_at).total_seconds(),
                )
            else:
                last_confirmation_at = getattr(self, "_confirmation_last_observed_at", {}).get(candidate_key)
                failed_gap = (
                    max(0.0, (observation.captured_at - last_confirmation_at).total_seconds())
                    if confirmation_started_at is not None and last_confirmation_at is not None
                    else None
                )
                # Missing evidence is not a measured negative pose. Preserve
                # only an existing timer for a bounded gap, never confirm here.
                confirmation_gap_allowed = (
                    failed_gap is not None
                    and failed_gap <= unknown_limit
                    and evidence_unknown
                )
                if confirmation_gap_allowed:
                    self._confirmation_unknown_since[candidate_key] = (last_confirmation_at, unknown_limit)
                    confirmation_duration = max(
                        0.0,
                        (observation.captured_at - confirmation_started_at).total_seconds(),
                    )
                else:
                    self._confirmation_unknown_since.pop(candidate_key, None)
                    self._confirmation_started_at.pop(candidate_key, None)
                    getattr(self, "_confirmation_last_observed_at", {}).pop(candidate_key, None)
                    confirmation_started_at = None
            confirmation_reset_reason = None
            if candidate_active and not confirmation_score_passed:
                if confirmation_started_at is None:
                    confirmation_reset_reason = (
                        "pose_evidence_timeout" if evidence_unknown and failed_gap is not None
                        else "lying_failed" if not lying_position_passed and not lying_unknown
                        else "confirmation_score_below_threshold" if not evidence_unknown else None
                    )
            track_report = replace(
                evaluated,
                candidate_started_now=candidate_started_now,
                candidate_was_pending=candidate_was_pending,
                candidate_active=candidate_active,
                candidate_expires_at=pending_until,
                minimum_candidate_score=self.rules.minimum_candidate_score,
                minimum_confirmation_score=self.rules.minimum_confirmation_score,
                confirmation_started_at=confirmation_started_at,
                confirmation_duration_seconds=confirmation_duration,
                confirmation_required_duration_seconds=self.rules.confirmation_minimum_duration_seconds,
                confirmation_reset_reason=confirmation_reset_reason,
                confirmation_wait_reason=(
                    "insufficient_pose_evidence" if candidate_active and lying_unknown
                    else "temporary_confirmation_gap" if not confirmation_score_passed and confirmation_started_at is not None
                    else None
                ),
                confirmation_missing_gap_seconds=(failed_gap or 0.0),
                counterfactual_rule_results=counterfactual_results,
            )

            confirmation_held = (
                confirmation_score_passed
                and confirmation_duration >= self.rules.confirmation_minimum_duration_seconds
            )
            if (not confirmation_held and getattr(self.rules, "depthwise_enabled", False)
                    and max(self.rules.minimum_candidate_score, self.rules.minimum_confirmation_score) <= 1.0):
                depthwise = DepthwiseFallRule(max(0.6, self.rules.confirmation_minimum_duration_seconds)).evaluate(
                    RuleContext(observation, history, self.config.pose.keypoint_confidence_threshold,
                                self.rules.body_axis_minimum_length_ratio),
                )
                track_report = replace(track_report, rule_results=track_report.rule_results + (depthwise,))
                if depthwise.passed and depthwise.value is not None:
                    confirmation_held = True
                    confirmation_duration = depthwise.value
                    candidate_score = confirmation_score = depthwise.weight
                    track_report = replace(
                        track_report, candidate_score=candidate_score, confirmation_score=confirmation_score,
                        candidate_active=True,
                        confirmation_started_at=observation.captured_at - timedelta(seconds=confirmation_duration),
                        confirmation_duration_seconds=confirmation_duration,
                        confirmation_required_duration_seconds=depthwise.threshold,
                        confirmation_reset_reason=None, confirmation_wait_reason=None,
                        confirmation_missing_gap_seconds=0.0,
                    )

            if not candidate_active and not confirmation_held:
                self._confirmation_started_at.pop(candidate_key, None)
                getattr(self, "_confirmation_last_observed_at", {}).pop(candidate_key, None)
                track_reports.append(track_report)
                continue

            # Динамическое движение обычно заканчивается раньше, чем становится
            # ясно, что человек остался лежать. Поэтому однажды открытый candidate
            # продолжает ждать confirmation на следующих кадрах этого track-а.
            if not confirmation_held:
                status = FallDecisionStatus.CANDIDATE
                priority = 1
                event_key = None
                detected = False
            else:
                last_fall_at = self._last_fall_at.get(candidate_key)
                elapsed = event_at - last_fall_at if last_fall_at else None
                in_cooldown = (
                    elapsed is not None
                    and timedelta() <= elapsed < timedelta(seconds=self.config.fall_cooldown_seconds)
                )
                status = FallDecisionStatus.COOLDOWN if in_cooldown else FallDecisionStatus.FALL_CONFIRMED
                priority = 2 if in_cooldown else 3
                event_key = None if in_cooldown else candidate_key
                detected = not in_cooldown

            track_report = replace(track_report, status=status)
            track_reports.append(track_report)
            decisions.append((
                priority,
                {
                    "detected": detected,
                    "status": status,
                    "track_id": observation.track_id,
                    "rule_results": [result.to_dict() for result in track_report.rule_results],
                    "candidate_score": candidate_score,
                    "candidate_score_required": self.rules.minimum_candidate_score,
                    "confirmation_score": confirmation_score,
                    "confirmation_score_required": self.rules.minimum_confirmation_score,
                    "confirmation_duration_seconds": confirmation_duration,
                    "confirmation_duration_required_seconds": track_report.confirmation_required_duration_seconds,
                },
                event_key,
            ))

        if decisions:
            _, selected, event_key = max(decisions, key=lambda item: item[0])
            selected["track_reports"] = FrameReport(tuple(track_reports)).to_list()
            if event_key is not None:
                self._last_fall_at[event_key] = event_at
                self._pending_candidates.pop(event_key, None)
                self._candidate_baselines.pop(event_key, None)
                self._confirmation_started_at.pop(event_key, None)
                getattr(self, "_confirmation_last_observed_at", {}).pop(event_key, None)
            return selected

        return {
            "detected": False,
            "status": FallDecisionStatus.NOT_CANDIDATE,
            "track_reports": FrameReport(tuple(track_reports)).to_list(),
            "candidate_score": 0.0,
            "candidate_score_required": self.rules.minimum_candidate_score,
            "confirmation_score": 0.0,
            "confirmation_score_required": self.rules.minimum_confirmation_score,
            "confirmation_duration_seconds": 0.0,
            "confirmation_duration_required_seconds": self.rules.confirmation_minimum_duration_seconds,
        }

    @staticmethod
    def _iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
        """Вычислить Intersection over Union двух bbox для сопоставления track-а."""
        left, top = max(first[0], second[0]), max(first[1], second[1])
        right, bottom = min(first[2], second[2]), min(first[3], second[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        if intersection <= 0:
            return 0.0
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        # Малый знаменатель защищает от вырожденных bbox и не создаёт NaN.
        return intersection / max(first_area + second_area - intersection, 1e-9)

    @staticmethod
    def _observation_json(value: PoseObservation) -> dict[str, Any]:
        """Сериализовать observation в стабильный JSON без внутреннего deque/track."""
        return {
            "track_id": value.track_id,
            "bbox_xyxy": [round(item, 2) for item in value.bbox_xyxy],
            "keypoints": [
                {"name": point.name, "x": round(point.x, 2), "y": round(point.y, 2), "confidence": round(point.confidence, 4)}
                for point in value.keypoints
            ],
        }
