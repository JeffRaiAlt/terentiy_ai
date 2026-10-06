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
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from time import perf_counter
from typing import Any

from terentiy_server.application.services import MlWorkItem, utc_iso
from terentiy_server.config.settings import MlConfig
from terentiy_server.diagnostics.images import MlDebugImageWriter
from terentiy_server.diagnostics.sink import MlDiagnosticSink, NullMlDiagnosticSink
from terentiy_server.domain.types import FallDecisionStatus
from terentiy_server.ml.fall_rules import AngularVelocityFallRule, FallRuleConfig, HipDownwardSpeedFallRule
from terentiy_server.ml.pose_rules import AspectRatioPositionRule, BodyOrientationPositionRule, filter_keypoint_confidence, has_minimum_keypoint_span
from terentiy_server.ml.providers import PersonCandidate, PoseCandidate, ProviderKeypoint, create_person_detector, create_pose_detector
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation, PoseRule, RuleContext


LOGGER = logging.getLogger(__name__)


@dataclass
class _Track:
    """Внутреннее изменяемое состояние одного человека в потоке агента."""
    bbox_xyxy: tuple[float, float, float, float]
    missed: int
    observations: deque[PoseObservation]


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
        diagnostics: MlDiagnosticSink | None = None,
        debug_images: MlDebugImageWriter | None = None,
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
        self.rules = FallRuleConfig.from_file(config.rules_path)
        self._candidate_rules = self._create_candidate_rules()
        self._confirmation_rules = self._create_confirmation_rules()
        self._person_model = create_person_detector(config.person, config.device)
        self._pose_model = create_pose_detector(config.pose, config.device)
        self._next_track_id = 1
        self._tracks: dict[str, dict[int, _Track]] = defaultdict(dict)
        # Cooldown относится к одному наблюдаемому человеку, а не ко всей
        # камере: разные люди могут упасть одновременно или последовательно.
        self._last_fall_at: dict[tuple[str, int], datetime] = {}
        # В virtual replay шкала rules может начаться заново после рестарта
        # агента. Это отдельное состояние от времени реального события.
        self._last_rule_time_by_agent: dict[str, datetime] = {}

    def _create_candidate_rules(self) -> tuple[PoseRule, ...]:
        """Собрать включённые правила положения из декларативной конфигурации."""
        rules: list[PoseRule] = []
        if self.rules.aspect_enabled:
            rules.append(AspectRatioPositionRule(self.rules.aspect_minimum_ratio))
        if self.rules.orientation_enabled:
            rules.append(BodyOrientationPositionRule(
                self.rules.orientation_window_seconds,
                self.rules.orientation_terminal_angle,
                self.rules.orientation_total_change,
                self.rules.orientation_maximum_backward,
            ))
        return tuple(rules)

    def _create_confirmation_rules(self) -> tuple[PoseRule, ...]:
        """Собрать включённые динамические правила падения."""
        rules: list[PoseRule] = []
        if self.rules.vertical_enabled:
            rules.append(HipDownwardSpeedFallRule(
                self.rules.vertical_minimum_speed,
                self.rules.vertical_comparison_interval_seconds,
                self.rules.vertical_comparison_tolerance_seconds,
                self.rules.vertical_maximum_current_to_reference_scale_ratio,
            ))
        if self.rules.angular_enabled:
            rules.append(AngularVelocityFallRule(
                self.rules.angular_terminal_angle,
                self.rules.angular_measurement_window_seconds,
                self.rules.angular_minimum_speed,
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
        # Person и pose запускаются отдельно: person-результат диагностический,
        # а pose даёт keypoints, по которым считаются правила падения.
        person_candidates = self._person_model.detect(image)
        people = self._people_json(person_candidates)
        # Сбросить историю до применения hysteresis: кадр из перезапущенного
        # virtual replay не должен получить пониженный порог старой сессии.
        self._reset_rewound_agent_timeline(item.agent_id, self._rule_time(item))
        poses, pose_diagnostics = self._detect_poses(image, person_candidates, item.agent_id)
        # Привязка pose к прошлому bbox создаёт устойчивый track_id, затем rules
        # получают историю только этого человека, а не всех людей в кадре.
        observations = self._build_observations(item, poses)
        # Cooldown — продуктовая защита от дубликатов событий. Он должен идти
        # по реальному времени захвата кадра, а не по времени внутри MP4,
        # которое используется только для физических скоростей pose-правил.
        fall = self._detect_fall(item.agent_id, item.captured_at, observations)
        # Это публичный сохранённый контракт captured_frames.analysis_json.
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
            "people": people,
            "poses": [self._observation_json(observation) for observation in observations],
            "pose_diagnostics": pose_diagnostics,
            "fall": fall,
            "processing_time_ms": round((perf_counter() - started) * 1000, 3),
        }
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
    ) -> tuple[list[tuple[tuple[float, float, float, float], tuple[Keypoint, ...]]], dict[str, Any]]:
        """Запустить pose внутри bbox каждого человека и вернуть общие координаты.

        Top-down путь сохраняет прежнее поведение edge-агента: расширенный crop
        повышает детализацию лежащей фигуры, а пустой результат повторяется после
        поворота crop на 90°. Bbox person detector-а остаётся bbox для tracker-а,
        поэтому смена pose-provider не дестабилизирует track_id.
        """
        result: list[tuple[tuple[float, float, float, float], tuple[Keypoint, ...]]] = []
        raw_candidates, rejected_by_rule = 0, {
            "MinimumKeypointSpanRule.initial": 0,
            "MinimumKeypointSpanRule.tracked": 0,
        }
        for person in people:
            crop, left, top = self._crop_person(image, person.bbox_xyxy)
            if crop is None:
                continue
            candidates = self._pose_model.detect(crop)
            rotated = False
            if not candidates:
                import cv2
                candidates = self._pose_model.detect(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
                rotated = True
            if not candidates:
                continue
            raw_candidates += len(candidates)
            candidates = [filter_keypoint_confidence(candidate, self.config.pose.keypoint_confidence_threshold) for candidate in candidates]
            minimum_span, span_rule_name = self._keypoint_span_threshold(agent_id, person.bbox_xyxy)
            before_span_filter = len(candidates)
            candidates = [candidate for candidate in candidates if has_minimum_keypoint_span(candidate, minimum_span)]
            rejected_by_rule[span_rule_name] += before_span_filter - len(candidates)
            if not candidates:
                continue
            selected = max(candidates, key=lambda candidate: candidate.confidence)
            result.append((
                person.bbox_xyxy,
                tuple(self._restore_keypoint(point, left, top, crop.shape[0], rotated) for point in selected.keypoints),
            ))
        rejected = {name: count for name, count in rejected_by_rule.items() if count}
        return result, {"raw_candidates": raw_candidates, "accepted_candidates": len(result), "rejected_by_rule": rejected}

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
        self, item: MlWorkItem, poses: list[tuple[tuple[float, float, float, float], tuple[Keypoint, ...]]]
    ) -> list[PoseObservation]:
        """Связать pose текущего JPEG с track-ами данного агента.

        Алгоритм: вычисляем IoU каждой пары ``старый track × новая pose``;
        сортируем пары по убыванию IoU; жадно выбираем непересекающиеся пары
        выше ``tracking_iou_threshold``. Непривязанные позы создают новые track,
        а track без совпадения удаляется после четырёх кадров. Это дешёвый
        tracker без отдельной ML-модели, достаточный для короткой истории правил.
        """
        rule_at = self._rule_time(item)
        self._reset_rewound_agent_timeline(item.agent_id, rule_at)
        tracks = self._tracks[item.agent_id]
        unmatched = set(range(len(poses)))
        assignments: dict[int, int] = {}
        # Сначала рассматриваем наиболее похожие bbox, чтобы один хороший матч
        # не был вытеснен несколькими более слабыми совпадениями.
        candidates = sorted(
            (
                (self._iou(track.bbox_xyxy, poses[index][0]), track_id, index)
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
            used_tracks.add(track_id)
            unmatched.remove(index)
        for track_id, track in list(tracks.items()):
            if track_id not in used_tracks:
                track.missed += 1
                if track.missed > self.config.tracking_max_consecutive_pose_misses:
                    del tracks[track_id]
        observations: list[PoseObservation] = []
        # History ограничена временем, а не числом кадров: частота камеры может
        # меняться, но физический интервал правила должен остаться постоянным.
        cutoff = rule_at - timedelta(seconds=self.config.tracking_history_seconds)
        for index, (bbox, keypoints) in enumerate(poses):
            track_id = assignments.get(index)
            if track_id is None:
                track_id, self._next_track_id = self._next_track_id, self._next_track_id + 1
                tracks[track_id] = _Track(bbox, 0, deque())
            track = tracks[track_id]
            track.bbox_xyxy, track.missed = bbox, 0
            observation = PoseObservation(rule_at, track_id, bbox, keypoints)
            while track.observations and track.observations[0].captured_at < cutoff:
                track.observations.popleft()
            track.observations.append(observation)
            observations.append(observation)
        return observations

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
            self._tracks[agent_id].clear()
            for key in [key for key in self._last_fall_at if key[0] == agent_id]:
                del self._last_fall_at[key]
        self._last_rule_time_by_agent[agent_id] = rule_at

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
    ) -> dict[str, Any]:
        """Применить двухступенчатые правила к новым observations кадра.

        Возвращается первое подтверждённое/подозрительное наблюдение: один кадр
        порождает не более одного ``FallEvent`` и одной команды записи клипа.
        Последовательность: candidate votes -> confirmation votes -> cooldown ->
        окончательное событие. ``cooldown`` подавляет повторный event, но остаётся
        в диагностике, чтобы было видно, почему событие не создано.

        TODO(multi-person-fall): сейчас метод возвращает первый candidate или
        confirmed observation в порядке pose-кандидатов. При нескольких людях
        оставшиеся observations данного кадра не голосуют. Нужен независимый
        результат для каждого track_id и явная политика выбора/создания событий.
        """
        for observation in observations:
            track = self._tracks[agent_id][observation.track_id]
            history = tuple(track.observations)
            candidate_matches = self._candidate_matches(observation, history)
            # Кандидат без минимального числа голосов не пишется как отдельный
            # статус: итог для всего кадра будет not_candidate.
            if len(candidate_matches) < self.rules.minimum_candidate_votes:
                continue
            confirmation_matches = self._confirmation_matches(observation, history)
            if len(confirmation_matches) < self.rules.minimum_confirmation_votes:
                return {
                    "detected": False,
                    "status": FallDecisionStatus.CANDIDATE,
                    "track_id": observation.track_id,
                    "candidate_rules": candidate_matches,
                    "confirmation_rules": confirmation_matches,
                    "candidate_votes": len(candidate_matches),
                    "candidate_votes_required": self.rules.minimum_candidate_votes,
                    "confirmation_votes": len(confirmation_matches),
                    "confirmation_votes_required": self.rules.minimum_confirmation_votes,
                }
            cooldown_key = (agent_id, observation.track_id)
            last_fall_at = self._last_fall_at.get(cooldown_key)
            elapsed = event_at - last_fall_at if last_fall_at else None
            if (
                elapsed is not None
                and timedelta() <= elapsed < timedelta(seconds=self.config.fall_cooldown_seconds)
            ):
                return {
                    "detected": False,
                    "status": FallDecisionStatus.COOLDOWN,
                    "track_id": observation.track_id,
                    "candidate_rules": candidate_matches,
                    "confirmation_rules": confirmation_matches,
                    "candidate_votes": len(candidate_matches),
                    "candidate_votes_required": self.rules.minimum_candidate_votes,
                    "confirmation_votes": len(confirmation_matches),
                    "confirmation_votes_required": self.rules.minimum_confirmation_votes,
                }
            self._last_fall_at[cooldown_key] = event_at
            return {
                "detected": True,
                "status": FallDecisionStatus.FALL_CONFIRMED,
                "track_id": observation.track_id,
                "candidate_rules": candidate_matches,
                "confirmation_rules": confirmation_matches,
                "candidate_votes": len(candidate_matches),
                "candidate_votes_required": self.rules.minimum_candidate_votes,
                "confirmation_votes": len(confirmation_matches),
                "confirmation_votes_required": self.rules.minimum_confirmation_votes,
            }
        return {
            "detected": False,
            "status": FallDecisionStatus.NOT_CANDIDATE,
            "candidate_votes": 0,
            "candidate_votes_required": self.rules.minimum_candidate_votes,
            "confirmation_votes": 0,
            "confirmation_votes_required": self.rules.minimum_confirmation_votes,
        }

    def _candidate_matches(self, current: PoseObservation, history: tuple[PoseObservation, ...]) -> list[str]:
        """Применить независимые статические правила положения тела."""
        context = RuleContext(
            current, history, self.config.pose.keypoint_confidence_threshold,
            self.rules.body_axis_minimum_length_ratio,
        )
        return [match for rule in self._candidate_rules if (match := rule.evaluate(context)) is not None]

    def _confirmation_matches(self, current: PoseObservation, history: tuple[PoseObservation, ...]) -> list[str]:
        """Применить независимые динамические правила подтверждения падения."""
        context = RuleContext(
            current, history, self.config.pose.keypoint_confidence_threshold,
            self.rules.body_axis_minimum_length_ratio,
        )
        return [match for rule in self._confirmation_rules if (match := rule.evaluate(context)) is not None]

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
