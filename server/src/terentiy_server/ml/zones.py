"""Критические зоны: присутствие человека на кадре и временная логика событий.

Модуль не зависит от ML provider, БД и HTTP. Worker получает описания зон
вместе с ``MlWorkItem``, а ``ZoneEvaluator`` по наблюдениям ``PoseObservation``
решает, нужно ли создать zone-событие. Цепочка одного кадра::

    observations -> anchor_point() для каждого человека
        -> point_in_polygon() для каждой зоны
        -> автомат состояния зоны (empty / occupied / away)
        -> событие или его отсутствие

Состояние ведётся для пары «агент + условие зоны», а не для track: смена ``track_id``
при кратковременной потере трекинга не обнуляет таймер, а несколько людей в
зоне не порождают дублирующих событий.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from enum import StrEnum
from typing import Any, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from terentiy_server.domain.types import ZONE_EVENT_TYPES, EventType, ZoneTriggerType
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation


MIN_POLYGON_VERTICES = 3
MAX_POLYGON_VERTICES = 12
MIN_POLYGON_AREA = 0.005
_EPSILON = 1e-9


# ---------------------------------------------------------------------------
# Описание зоны


ALL_DAYS = frozenset(range(1, 8))


@dataclass(frozen=True)
class ZoneSchedule:
    """Когда действует условие: дни недели и, необязательно, часы.

    ``days`` — ISO-номера дней (1 — понедельник … 7 — воскресенье). Без
    ``start``/``end`` условие действует весь выбранный день. Интервал может
    переходить через полночь; тогда день недели — это день начала интервала:
    «пятница 23:00–07:00» действует с вечера пятницы до утра субботы.
    """

    start: time | None
    end: time | None
    timezone: str
    days: frozenset[int] = ALL_DAYS

    @property
    def has_hours(self) -> bool:
        return self.start is not None and self.end is not None

    def is_active(self, at: datetime) -> bool:
        return self.window_at(at) is not None

    def window_at(self, at: datetime) -> tuple[datetime, datetime] | None:
        """Интервал расписания, внутри которого лежит ``at``, в UTC; иначе ``None``."""
        tz = ZoneInfo(self.timezone)
        local = at.astimezone(tz)
        if not self.has_hours:
            if local.isoweekday() not in self.days:
                return None
            start = datetime.combine(local.date(), time(0, 0), tz)
            return start.astimezone(timezone.utc), (start + timedelta(days=1)).astimezone(timezone.utc)
        assert self.start is not None and self.end is not None
        if self.start < self.end:
            starts = [local.date()]
        else:
            # Ночной интервал: сегодняшний вечер или вчерашний, продолжающийся утром.
            starts = [local.date(), local.date() - timedelta(days=1)]
        for day in starts:
            if day.isoweekday() not in self.days:
                continue
            start = datetime.combine(day, self.start, tz)
            end_day = day if self.start < self.end else day + timedelta(days=1)
            end = datetime.combine(end_day, self.end, tz)
            if start <= local < end:
                return start.astimezone(timezone.utc), end.astimezone(timezone.utc)
        return None

    def windows_between(self, after: datetime, before: datetime) -> list[tuple[datetime, datetime]]:
        """Интервалы расписания, целиком лежащие в ``[after, before]``, по порядку, в UTC.

        Нужны, чтобы заметить окна, которые прошли, пока камера молчала.
        Просматривается не больше 40 суток.
        """
        tz = ZoneInfo(self.timezone)
        first = max(after, before - timedelta(days=40)).astimezone(tz).date() - timedelta(days=1)
        last = before.astimezone(tz).date()
        result = []
        day = first
        while day <= last:
            if day.isoweekday() in self.days:
                if self.has_hours:
                    assert self.start is not None and self.end is not None
                    start = datetime.combine(day, self.start, tz)
                    end_day = day if self.start < self.end else day + timedelta(days=1)
                    end = datetime.combine(end_day, self.end, tz)
                else:
                    start = datetime.combine(day, time(0, 0), tz)
                    end = start + timedelta(days=1)
                if start >= after and end <= before:
                    result.append((start.astimezone(timezone.utc), end.astimezone(timezone.utc)))
            day += timedelta(days=1)
        return result

    def as_stored_json(self) -> dict[str, Any]:
        """Расписание для ``zone_rules.schedule_json``: без часового пояса — он общий у дома."""
        result = self.as_json()
        del result["timezone"]
        return result

    def as_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {"timezone": self.timezone, "days": sorted(self.days)}
        if self.has_hours:
            assert self.start is not None and self.end is not None
            result["from"] = self.start.strftime("%H:%M")
            result["to"] = self.end.strftime("%H:%M")
        return result


@dataclass(frozen=True)
class ZoneDefinition:
    """Неизменяемый снимок одного условия зоны для worker-а.

    Зона (место) и условие хранятся в разных таблицах; worker получает их
    уже соединёнными: одна запись на каждое условие. У зоны с тремя условиями
    будет три записи с одинаковым контуром и разными ``rule_id``.
    """

    zone_id: str
    version: int
    name: str
    polygon: tuple[tuple[float, float], ...]
    trigger_type: ZoneTriggerType
    trigger_seconds: int | None
    schedule: ZoneSchedule | None
    rule_id: str = ""
    rule_version: int = 1
    # Сохранённое в БД состояние условия (``zone_rules.state_json``): ход
    # пребывания или проверки визитов. Переживает перезапуск worker и переход
    # агента к другому worker. ``None`` — условие ещё не наблюдалось.
    state: dict[str, Any] | None = None

    @property
    def state_key(self) -> str:
        """Ключ состояния: у каждого условия своё пребывание и свой таймер."""
        return self.rule_id or self.zone_id

    def snapshot(self) -> dict[str, Any]:
        """JSON зоны на момент события; не меняется после редактирования зоны."""
        trigger: dict[str, Any] = {"type": self.trigger_type.value}
        if self.trigger_seconds is not None:
            trigger["seconds"] = self.trigger_seconds
        return {
            "zone_id": self.zone_id,
            "rule_id": self.rule_id,
            "version": self.version,
            "rule_version": self.rule_version,
            "name": self.name,
            "polygon": [[x, y] for x, y in self.polygon],
            "trigger": trigger,
            "schedule": self.schedule.as_json() if self.schedule else None,
        }


@dataclass(frozen=True)
class ZoneRuleConfig:
    """Технические пороги временной логики; пользователю не показываются."""

    enter_frames: int = 2
    exit_grace_seconds: float = 5.0
    absence_arm_seconds: float = 60.0
    cooldown_seconds: float = 600.0
    # Визитом считается непрерывное пребывание в зоне не короче этого.
    visit_min_seconds: float = 20.0
    # Перерыв между кадрами длиннее этого считается временем без наблюдения.
    coverage_gap_seconds: float = 60.0
    # Если без наблюдения прошло больше этой доли окна или периода, условие
    # «не посетил» не утверждается, а сообщается «не удалось проверить».
    unverified_ratio: float = 0.1
    # Состояние условия пишется в БД при значимом изменении и не реже, чем раз
    # в столько секунд, — а не на каждом кадре.
    state_checkpoint_seconds: float = 30.0


# ---------------------------------------------------------------------------
# Геометрия


def polygon_area(polygon: Sequence[tuple[float, float]]) -> float:
    """Площадь многоугольника по формуле шнурования (в долях кадра)."""
    total = 0.0
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]) -> bool:
    return (
        abs(_orientation(a, b, p)) <= _EPSILON
        and min(a[0], b[0]) - _EPSILON <= p[0] <= max(a[0], b[0]) + _EPSILON
        and min(a[1], b[1]) - _EPSILON <= p[1] <= max(a[1], b[1]) + _EPSILON
    )


def _segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    o1, o2, o3, o4 = _orientation(a, b, c), _orientation(a, b, d), _orientation(c, d, a), _orientation(c, d, b)
    if ((o1 > _EPSILON and o2 < -_EPSILON) or (o1 < -_EPSILON and o2 > _EPSILON)) and (
        (o3 > _EPSILON and o4 < -_EPSILON) or (o3 < -_EPSILON and o4 > _EPSILON)
    ):
        return True
    return _on_segment(a, b, c) or _on_segment(a, b, d) or _on_segment(c, d, a) or _on_segment(c, d, b)


def is_self_intersecting(polygon: Sequence[tuple[float, float]]) -> bool:
    """Проверить пересечение несмежных сторон, в том числе касание вершиной."""
    count = len(polygon)
    edges = [(polygon[index], polygon[(index + 1) % count]) for index in range(count)]
    for first in range(count):
        for second in range(first + 1, count):
            # Соседние стороны имеют общую вершину по построению.
            if second == first + 1 or (first == 0 and second == count - 1):
                continue
            if _segments_intersect(*edges[first], *edges[second]):
                return True
    return False


def polygon_error(polygon: Sequence[tuple[float, float]]) -> str | None:
    """Вернуть причину непригодности контура или ``None``.

    Правила совпадают с проверкой в мобильном приложении: 3–12 вершин в
    диапазоне ``[0, 1]``, без самопересечений, площадь не меньше 0,5 % кадра.
    """
    if not MIN_POLYGON_VERTICES <= len(polygon) <= MAX_POLYGON_VERTICES:
        return f"polygon must have {MIN_POLYGON_VERTICES}-{MAX_POLYGON_VERTICES} vertices"
    if any(not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1) for x, y in polygon):
        return "polygon coordinates must be within [0, 1]"
    if is_self_intersecting(polygon):
        return "polygon edges must not intersect"
    if polygon_area(polygon) < MIN_POLYGON_AREA:
        return "polygon area is too small"
    return None


def point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray casting; точка на границе считается внутренней."""
    count = len(polygon)
    for index in range(count):
        if _on_segment(polygon[index], polygon[(index + 1) % count], (x, y)):
            return True
    inside = False
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        if (y1 > y) != (y2 > y):
            crossing = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing:
                inside = not inside
    return inside


# ---------------------------------------------------------------------------
# Точка опоры человека


class AnchorSource(StrEnum):
    ANKLES = "ankles"
    ANKLE = "ankle"
    BBOX_BOTTOM = "bbox_bottom"
    HIPS = "hips"
    BBOX_CENTER = "bbox_center"


class AnchorQuality(StrEnum):
    FULL = "full"
    PARTIAL = "partial"


@dataclass(frozen=True)
class AnchorPoint:
    """Нормализованная точка контакта человека с полом."""

    track_id: int
    x: float
    y: float
    source: AnchorSource
    quality: AnchorQuality

    def as_json(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "source": self.source.value,
            "quality": self.quality.value,
        }


def anchor_point(
    observation: PoseObservation,
    width: int,
    height: int,
    keypoint_confidence_threshold: float,
    lying_aspect_ratio: float,
) -> AnchorPoint:
    """Выбрать точку, по которой проверяется присутствие в зоне.

    Центр bbox не годится: из-за перспективы человек перед зоной визуально её
    перекрывает. Для стоящего человека берётся середина лодыжек, затем одна
    лодыжка, затем середина нижней стороны bbox. Для лежащего (bbox шире
    ``lying_aspect_ratio`` × высота) — середина бёдер или центр bbox.
    Если bbox касается нижнего края кадра, ноги обрезаны и точка ``partial``.
    """
    x1, y1, x2, y2 = observation.bbox_xyxy
    points: dict[str, Keypoint] = {
        point.name: point for point in observation.keypoints if point.confidence >= keypoint_confidence_threshold
    }
    bbox_height = y2 - y1
    lying = bbox_height > 0 and (x2 - x1) / bbox_height >= lying_aspect_ratio
    if lying:
        hips = [points[name] for name in ("left_hip", "right_hip") if name in points]
        if hips:
            px, py, source = sum(p.x for p in hips) / len(hips), sum(p.y for p in hips) / len(hips), AnchorSource.HIPS
        else:
            px, py, source = (x1 + x2) / 2, (y1 + y2) / 2, AnchorSource.BBOX_CENTER
    else:
        ankles = [points[name] for name in ("left_ankle", "right_ankle") if name in points]
        if len(ankles) == 2:
            px, py, source = (ankles[0].x + ankles[1].x) / 2, (ankles[0].y + ankles[1].y) / 2, AnchorSource.ANKLES
        elif ankles:
            px, py, source = ankles[0].x, ankles[0].y, AnchorSource.ANKLE
        else:
            px, py, source = (x1 + x2) / 2, y2, AnchorSource.BBOX_BOTTOM
    # Нижние 1 % кадра считаем краем: detector редко выдаёт ровно height.
    cut_off = not lying and y2 >= height * 0.99 and source is AnchorSource.BBOX_BOTTOM
    quality = AnchorQuality.PARTIAL if cut_off else AnchorQuality.FULL
    return AnchorPoint(
        observation.track_id,
        min(max(px / width, 0.0), 1.0),
        min(max(py / height, 0.0), 1.0),
        source,
        quality,
    )


# ---------------------------------------------------------------------------
# Временная логика


class ZonePhase(StrEnum):
    EMPTY = "empty"
    OCCUPIED = "occupied"
    AWAY = "away"
    INACTIVE = "inactive"


@dataclass
class _ZoneState:
    version: tuple[int, int]
    phase: ZonePhase = ZonePhase.EMPTY
    consecutive_inside: int = 0
    first_inside_at: datetime | None = None
    entered_at: datetime | None = None
    last_inside_at: datetime | None = None
    left_at: datetime | None = None
    armed: bool = False
    event_emitted: bool = False
    last_frame_at: datetime | None = None
    last_event_at: datetime | None = None

    # Состояние только что восстановлено из БД: первый кадр сверяется с ним
    # с поправкой на интервал сохранения.
    restored: bool = False

    def reset(self) -> None:
        """Сбросить пребывание, сохранив только время последнего события."""
        last_event_at, version = self.last_event_at, self.version
        self.__dict__.update(_ZoneState(version).__dict__)
        self.last_event_at = last_event_at

    def as_json(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "consecutive_inside": self.consecutive_inside,
            "first_inside_at": _iso(self.first_inside_at),
            "entered_at": _iso(self.entered_at),
            "last_inside_at": _iso(self.last_inside_at),
            "left_at": _iso(self.left_at),
            "armed": self.armed,
            "event_emitted": self.event_emitted,
            "last_frame_at": _iso(self.last_frame_at),
            "last_event_at": _iso(self.last_event_at),
        }

    @classmethod
    def from_json(cls, version: tuple[int, int], value: dict[str, Any]) -> "_ZoneState":
        """Восстановить состояние из БД; нечитаемое значение даёт чистое состояние."""
        try:
            phase = ZonePhase(str(value.get("phase", ZonePhase.EMPTY.value)))
        except ValueError:
            return cls(version)
        return cls(
            version=version,
            phase=phase,
            consecutive_inside=int(value.get("consecutive_inside") or 0),
            first_inside_at=_parse_iso(value.get("first_inside_at")),
            entered_at=_parse_iso(value.get("entered_at")),
            last_inside_at=_parse_iso(value.get("last_inside_at")),
            left_at=_parse_iso(value.get("left_at")),
            armed=bool(value.get("armed")),
            event_emitted=bool(value.get("event_emitted")),
            last_frame_at=_parse_iso(value.get("last_frame_at")),
            last_event_at=_parse_iso(value.get("last_event_at")),
            restored=True,
        )


@dataclass
class _Presence:
    """Непрерывное пребывание человека в месте — для подсчёта визитов."""

    entered_at: datetime | None = None
    last_inside_at: datetime | None = None
    counted: bool = False
    last_frame_at: datetime | None = None


@dataclass
class ZoneEvaluator:
    """Состояние зон всех агентов одного worker-процесса.

    Кадры одного агента обрабатываются последовательно одним worker благодаря
    lease. Рабочее состояние условий живёт в памяти, а его снимок worker
    сохраняет в ``zone_rules.state_json``: результат содержит ``rule_state``,
    когда снимок пора записать (значимое изменение или прошло
    ``state_checkpoint_seconds``). После перезапуска worker состояние
    восстанавливается из ``ZoneDefinition.state``.
    """

    config: ZoneRuleConfig
    keypoint_confidence_threshold: float
    lying_aspect_ratio: float
    _states: dict[str, dict[str, _ZoneState]] = field(default_factory=dict)
    _presence: dict[str, dict[str, _Presence]] = field(default_factory=dict)
    # Состояние проверок «не посетил»; при перезапуске берётся из БД.
    _checks: dict[str, dict[tuple[str, int], dict[str, Any]]] = field(default_factory=dict)
    # Что и когда последний раз отдано на запись в БД, по условию.
    _saved: dict[str, dict[str, tuple[dict[str, Any], datetime]]] = field(default_factory=dict)

    def reset_agent(self, agent_id: str) -> None:
        self._states.pop(agent_id, None)
        self._presence.pop(agent_id, None)
        self._checks.pop(agent_id, None)
        self._saved.pop(agent_id, None)

    def evaluate(
        self,
        agent_id: str,
        at: datetime,
        width: int,
        height: int,
        observations: Sequence[PoseObservation],
        zones: Sequence[ZoneDefinition],
    ) -> list[dict[str, Any]]:
        """Обработать кадр и вернуть диагностику по каждой переданной зоне.

        У элемента с событием заполнено поле ``event``; worker создаёт по нему
        ``ZoneEvent``. Зоны, которых больше нет в списке (удалены),
        забываются.
        """
        states = self._states.setdefault(agent_id, {})
        checks = self._checks.setdefault(agent_id, {})
        saved = self._saved.setdefault(agent_id, {})
        # Условия, которых больше нет в списке (удалены), забываются целиком.
        active = {zone.state_key for zone in zones}
        for key in [key for key in states if key not in active]:
            del states[key]
        for key in [key for key in checks if key[0] not in active]:
            del checks[key]
        for key in [key for key in saved if key not in active]:
            del saved[key]
        anchors = [
            anchor_point(observation, width, height, self.keypoint_confidence_threshold, self.lying_aspect_ratio)
            for observation in observations
        ] if width > 0 and height > 0 else []
        visits = self._track_visits(agent_id, at, anchors, zones)
        results = []
        for zone in zones:
            if zone.trigger_type in (ZoneTriggerType.MISSED_WINDOW, ZoneTriggerType.NO_VISIT):
                result, state = self._evaluate_check(checks, zone, at, anchors, visits.get(zone.zone_id))
            else:
                result, state = self._evaluate_zone(states, zone, at, anchors)
            if zone.zone_id in visits:
                result["visit_at"] = _iso(visits[zone.zone_id])
            if self._due_for_save(saved, zone, at, state):
                result["rule_state"] = state
            results.append(result)
        return results

    def _due_for_save(
        self, saved: dict[str, tuple[dict[str, Any], datetime]], zone: ZoneDefinition, at: datetime, state: dict[str, Any],
    ) -> bool:
        """Пора ли записать снимок состояния в БД.

        Время последнего кадра меняется на каждом кадре и само по себе запись
        не вызывает: снимок пишется при любом другом изменении либо раз в
        ``state_checkpoint_seconds``.
        """
        meaningful = {key: value for key, value in state.items() if key not in _VOLATILE_STATE_KEYS}
        meaningful["_version"] = zone.rule_version
        previous = saved.get(zone.state_key)
        checkpoint = timedelta(seconds=self.config.state_checkpoint_seconds)
        if previous is not None and previous[0] == meaningful and timedelta() <= at - previous[1] < checkpoint:
            return False
        saved[zone.state_key] = (meaningful, at)
        return True

    # --- визиты --------------------------------------------------------------

    def _track_visits(
        self, agent_id: str, at: datetime, anchors: list[AnchorPoint], zones: Sequence[ZoneDefinition],
    ) -> dict[str, datetime]:
        """Найти зоны, где человек только что пробыл ``visit_min_seconds``.

        Визит — свойство места, а не условия: он считается один раз на зону,
        сколько бы условий у неё ни было. Возвращает зону → время начала визита
        для визитов, засчитанных на этом кадре.
        """
        presence = self._presence.setdefault(agent_id, {})
        polygons = {zone.zone_id: zone.polygon for zone in zones}
        for zone_id in [zone_id for zone_id in presence if zone_id not in polygons]:
            del presence[zone_id]
        grace = timedelta(seconds=self.config.exit_grace_seconds)
        minimum = timedelta(seconds=self.config.visit_min_seconds)
        counted: dict[str, datetime] = {}
        for zone_id, polygon in polygons.items():
            state = presence.setdefault(zone_id, _Presence())
            if state.last_frame_at is not None and (at < state.last_frame_at or at - state.last_frame_at > grace):
                state.entered_at, state.last_inside_at, state.counted = None, None, False
            state.last_frame_at = at
            inside = [anchor for anchor in anchors if point_in_polygon(anchor.x, anchor.y, polygon)]
            occupied = any(a.quality is AnchorQuality.FULL for a in inside) or (bool(inside) and state.entered_at is not None)
            if occupied:
                state.entered_at = state.entered_at or at
                state.last_inside_at = at
            elif state.last_inside_at is not None and at - state.last_inside_at > grace:
                state.entered_at, state.last_inside_at, state.counted = None, None, False
            if state.entered_at is not None and not state.counted and at - state.entered_at >= minimum:
                state.counted = True
                counted[zone_id] = state.entered_at
        return counted

    # --- «не посетил» ----------------------------------------------------------

    def _evaluate_check(
        self,
        checks: dict[tuple[str, int], dict[str, Any]],
        zone: ZoneDefinition,
        at: datetime,
        anchors: list[AnchorPoint],
        visit_at: datetime | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Проверка «ни разу не зашёл»: окно расписания или скользящий период.

        Состояние хранится в БД (``zone_rules.state_json``), чтобы
        проверка на несколько дней переживала перезапуск worker. Перерывы между
        кадрами длиннее ``coverage_gap_seconds`` копятся как время без
        наблюдения; если его больше ``unverified_ratio`` окна, вместо «не
        посетил» приходит «не удалось проверить».
        """
        key = (zone.state_key, zone.rule_version)
        for stale in [k for k in checks if k[0] == zone.state_key and k != key]:
            del checks[stale]
        state = checks.get(key)
        if state is None:
            state = checks[key] = dict(zone.state or {})
        last = _parse_iso(state.get("last_frame_at"))
        if last is not None and at < last:
            # Время пошло назад (перезапуск virtual replay): начать проверку заново.
            state.clear()
            last = None
        gap = timedelta(seconds=self.config.coverage_gap_seconds)
        gap_start = last if last is not None and at - last > gap else None
        if zone.trigger_type is ZoneTriggerType.MISSED_WINDOW:
            event = self._check_window(state, zone, at, last, gap_start, visit_at)
        else:
            event = self._check_period(state, zone, at, gap_start, visit_at)
        state["last_frame_at"] = _iso(at)
        inside = [anchor for anchor in anchors if point_in_polygon(anchor.x, anchor.y, zone.polygon)]
        return {
            "zone_id": zone.zone_id,
            "zone_version": zone.version,
            "rule_id": zone.rule_id,
            "rule_version": zone.rule_version,
            "state": "checking",
            "points": [anchor.as_json() for anchor in inside],
            "event": event,
        }, dict(state)

    def _check_window(
        self, state: dict[str, Any], zone: ZoneDefinition, at: datetime,
        last: datetime | None, gap_start: datetime | None, visit_at: datetime | None,
    ) -> dict[str, Any] | None:
        event = None
        start, end = _parse_iso(state.get("window_start")), _parse_iso(state.get("window_end"))
        if start is not None and end is not None and at >= end:
            uncovered = float(state.get("uncovered", 0.0)) + _overlap(gap_start, at, start, end)
            if not state.get("skip") and not state.get("visited"):
                event = self._check_event(zone, start, end, uncovered)
            for name in ("window_start", "window_end", "visited", "skip", "uncovered"):
                state.pop(name, None)
            start = end = None
        if event is None and gap_start is not None and zone.schedule is not None:
            # Камера молчала дольше целого окна: такие окна не наблюдались вовсе.
            missed = zone.schedule.windows_between(gap_start, at)
            if missed:
                seconds = sum((window_end - window_start).total_seconds() for window_start, window_end in missed)
                event = self._check_event(zone, missed[0][0], missed[-1][1], seconds)
        window = zone.schedule.window_at(at) if zone.schedule is not None else None
        if window is not None:
            if start is None:
                start, end = window
                state["window_start"], state["window_end"] = _iso(start), _iso(end)
                state["visited"], state["uncovered"] = False, 0.0
                # Условие появилось или worker впервые увидел камеру посреди
                # окна: начало окна не наблюдалось, это окно не проверяется.
                state["skip"] = last is None and at - start > timedelta(seconds=self.config.coverage_gap_seconds)
                if last is not None and gap_start is not None:
                    state["uncovered"] = _overlap(gap_start, at, start, end)
            elif gap_start is not None:
                assert end is not None
                state["uncovered"] = float(state.get("uncovered", 0.0)) + _overlap(gap_start, at, start, end)
            if visit_at is not None:
                state["visited"] = True
        return event

    def _check_period(
        self, state: dict[str, Any], zone: ZoneDefinition, at: datetime,
        gap_start: datetime | None, visit_at: datetime | None,
    ) -> dict[str, Any] | None:
        period = timedelta(seconds=zone.trigger_seconds or 0)
        start = _parse_iso(state.get("period_start"))
        if start is None:
            # Отсчёт начинается с первого кадра после создания условия.
            state["period_start"], state["uncovered"] = _iso(at), 0.0
            return None
        if gap_start is not None:
            state["uncovered"] = float(state.get("uncovered", 0.0)) + (at - gap_start).total_seconds()
        if visit_at is not None:
            state["period_start"], state["uncovered"] = _iso(at), 0.0
            return None
        if at - start >= period:
            event = self._check_event(zone, start, at, float(state.get("uncovered", 0.0)))
            # Следующее напоминание — через такой же период, если визита так и не будет.
            state["period_start"], state["uncovered"] = _iso(at), 0.0
            return event
        return None

    def _check_event(self, zone: ZoneDefinition, start: datetime, end: datetime, uncovered: float) -> dict[str, Any]:
        length = max((end - start).total_seconds(), 1.0)
        unverified = uncovered > length * self.config.unverified_ratio
        return {
            "event_type": (EventType.ZONE_UNVERIFIED if unverified else ZONE_EVENT_TYPES[zone.trigger_type]).value,
            "occupied_since": None,
            "left_at": None,
            "period_start": _iso(start),
            "period_end": _iso(end),
            "uncovered_seconds": round(uncovered, 1),
            "track_ids": [],
            "zone": zone.snapshot(),
        }

    def _evaluate_zone(
        self, states: dict[str, _ZoneState], zone: ZoneDefinition, at: datetime, anchors: list[AnchorPoint],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Изменение контура зоны или самого условия начинает пребывание заново.
        version = (zone.version, zone.rule_version)
        state = states.get(zone.state_key)
        if state is None or state.version != version:
            # Новый worker продолжает с сохранённого снимка; снимок старой
            # версии условия сюда не попадает — API очищает его при изменении.
            restored = _ZoneState.from_json(version, zone.state) if zone.state else None
            state = states[zone.state_key] = restored if restored is not None else _ZoneState(version)
        grace = timedelta(seconds=self.config.exit_grace_seconds)
        # Снимок в БД отстаёт от последнего кадра не больше чем на интервал
        # сохранения, поэтому после восстановления допуск шире.
        tolerance = grace + timedelta(seconds=self.config.state_checkpoint_seconds) if state.restored else grace
        # Откат времени (перезапуск virtual replay) или пропуск кадров дольше
        # допуска: пребывание сбрасывается без события. Недоступность камеры
        # отражается статусами контура, а не zone-событием.
        if state.last_frame_at is not None and at < state.last_frame_at:
            state.reset()
            state.last_event_at = None
        elif state.last_frame_at is not None and at - state.last_frame_at > tolerance:
            state.reset()
        elif state.restored and state.phase is ZonePhase.OCCUPIED:
            # Человек был в зоне на момент снимка; кадры между снимком и
            # перезапуском не теряют его пребывание.
            state.last_inside_at = at
        state.restored = False
        state.last_frame_at = at
        inside = [anchor for anchor in anchors if point_in_polygon(anchor.x, anchor.y, zone.polygon)]
        result: dict[str, Any] = {
            "zone_id": zone.zone_id,
            "zone_version": zone.version,
            "rule_id": zone.rule_id,
            "rule_version": zone.rule_version,
        }
        if zone.schedule is not None and not zone.schedule.is_active(at):
            state.reset()
            state.last_frame_at = at
            return {**result, "state": ZonePhase.INACTIVE.value, "points": [anchor.as_json() for anchor in inside], "event": None}, state.as_json()
        full_inside = any(anchor.quality is AnchorQuality.FULL for anchor in inside)
        # Обрезанные ноги продлевают уже начатое пребывание, но не открывают новое.
        occupied_now = full_inside or (bool(inside) and state.phase is ZonePhase.OCCUPIED)
        event_type, suppressed = self._advance(state, zone, at, occupied_now, grace)
        event = None
        if event_type is not None:
            event = {
                "event_type": event_type,
                "occupied_since": _iso(state.entered_at) if zone.trigger_type is not ZoneTriggerType.ABSENCE else None,
                "left_at": _iso(state.left_at) if zone.trigger_type is ZoneTriggerType.ABSENCE else None,
                "track_ids": sorted({anchor.track_id for anchor in inside}),
                "zone": zone.snapshot(),
            }
            if zone.trigger_type is ZoneTriggerType.ABSENCE:
                # После события «не вернулся» зона начинает наблюдение заново.
                state.reset()
                state.last_frame_at = at
        return {
            **result,
            "state": state.phase.value,
            "occupied_since": _iso(state.entered_at),
            "left_at": _iso(state.left_at),
            "points": [anchor.as_json() for anchor in inside],
            "event": event,
            **({"suppressed": suppressed} if suppressed else {}),
        }, state.as_json()

    def _advance(
        self, state: _ZoneState, zone: ZoneDefinition, at: datetime, occupied_now: bool, grace: timedelta,
    ) -> tuple[str | None, str | None]:
        """Сделать один шаг автомата; вернуть тип события и причину подавления."""
        trigger = zone.trigger_type
        seconds = timedelta(seconds=zone.trigger_seconds or 0)
        if state.phase in (ZonePhase.EMPTY, ZonePhase.AWAY):
            if occupied_now:
                state.consecutive_inside += 1
                state.first_inside_at = state.first_inside_at or at
                if state.consecutive_inside >= self.config.enter_frames:
                    returned = state.phase is ZonePhase.AWAY
                    state.phase, state.entered_at, state.last_inside_at = ZonePhase.OCCUPIED, state.first_inside_at, at
                    state.consecutive_inside, state.first_inside_at, state.left_at = 0, None, None
                    state.event_emitted = False
                    # Возврат в зону «absence» сохраняет взвод: человек уже
                    # находился в ней достаточно долго.
                    state.armed = returned and state.armed
                    if trigger is ZoneTriggerType.INSTANT:
                        return self._emit(state, zone, at)
                return None, None
            state.consecutive_inside, state.first_inside_at = 0, None
            if state.phase is ZonePhase.AWAY and not state.event_emitted and state.left_at and at - state.left_at >= seconds:
                return self._emit(state, zone, at)
            return None, None
        # OCCUPIED
        if occupied_now:
            state.last_inside_at = at
        elif state.last_inside_at is not None and at - state.last_inside_at > grace:
            if trigger is ZoneTriggerType.ABSENCE and state.armed:
                state.phase, state.left_at, state.event_emitted = ZonePhase.AWAY, state.last_inside_at, False
                state.entered_at = None
            else:
                state.reset()
                state.last_frame_at = at
            return None, None
        if trigger is ZoneTriggerType.ABSENCE and state.entered_at is not None:
            if at - state.entered_at >= timedelta(seconds=self.config.absence_arm_seconds):
                state.armed = True
        if (
            trigger is ZoneTriggerType.DWELL
            and not state.event_emitted
            and state.entered_at is not None
            and at - state.entered_at >= seconds
        ):
            return self._emit(state, zone, at)
        return None, None

    def _emit(self, state: _ZoneState, zone: ZoneDefinition, at: datetime) -> tuple[str | None, str | None]:
        state.event_emitted = True
        cooldown = timedelta(seconds=self.config.cooldown_seconds)
        if state.last_event_at is not None and timedelta() <= at - state.last_event_at < cooldown:
            return None, "cooldown"
        state.last_event_at = at
        return ZONE_EVENT_TYPES[zone.trigger_type].value, None


# Поля снимка, которые меняются на каждом кадре и сами по себе запись не вызывают.
_VOLATILE_STATE_KEYS = frozenset({"last_frame_at", "last_inside_at"})


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _overlap(gap_start: datetime | None, gap_end: datetime, start: datetime, end: datetime) -> float:
    """Сколько секунд перерыва в наблюдении пришлось на окно ``[start, end)``."""
    if gap_start is None:
        return 0.0
    return max(0.0, (min(gap_end, end) - max(gap_start, start)).total_seconds())


def validate_timezone(name: Any) -> str:
    """Вернуть имя IANA-зоны или бросить ``ValueError``."""
    timezone_name = str(name or "").strip()
    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError("timezone must be an IANA time zone, e.g. Europe/Moscow") from error
    return timezone_name


def parse_schedule(value: Any, timezone_name: str | None = None) -> ZoneSchedule | None:
    """Разобрать ``{"from", "to", "days"}``; ``None`` — действует всегда.

    ``from``/``to`` в формате ``HH:MM`` задаются вместе или не задаются вовсе
    (тогда условие действует весь выбранный день). ``days`` — ISO-номера дней
    недели 1–7, по умолчанию все. Часы считаются по часам дома:
    ``timezone_name`` — часовой пояс агента из ``zone_settings``; без него
    берётся ``schedule.timezone``. Бросает ``ValueError`` с понятной причиной;
    используется и API, и worker.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("schedule must be an object or null")
    timezone_name = validate_timezone(timezone_name if timezone_name is not None else value.get("timezone"))
    raw_from, raw_to = value.get("from"), value.get("to")
    if (raw_from is None) != (raw_to is None):
        raise ValueError("schedule.from and schedule.to must be set together")
    start = end = None
    if raw_from is not None:
        try:
            start = time.fromisoformat(str(raw_from)).replace(second=0, microsecond=0)
            end = time.fromisoformat(str(raw_to)).replace(second=0, microsecond=0)
        except ValueError as error:
            raise ValueError("schedule.from and schedule.to must be HH:MM") from error
        if start == end:
            raise ValueError("schedule.from and schedule.to must differ")
    raw_days = value.get("days", sorted(ALL_DAYS))
    if (
        not isinstance(raw_days, list)
        or not raw_days
        or any(not isinstance(day, int) or isinstance(day, bool) or not 1 <= day <= 7 for day in raw_days)
        or len(set(raw_days)) != len(raw_days)
    ):
        raise ValueError("schedule.days must be a non-empty list of distinct ISO weekdays 1-7")
    return ZoneSchedule(start, end, timezone_name, frozenset(raw_days))
