"""Pure occupancy, schedule and dwell-time policies; no database or transport."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import hypot
from typing import Any
from zoneinfo import ZoneInfo

from terentiy_server.domain.zones import contains


@dataclass(frozen=True)
class RuleSpec:
    id: str
    trigger: str
    hold_seconds: int
    active_from: str | None = None
    active_to: str | None = None
    time_zone: str | None = None

    def window(self, captured_at: datetime) -> str | None:
        if self.active_from is None:
            return "always"
        local = captured_at.astimezone(ZoneInfo(self.time_zone))
        clock = local.strftime("%H:%M")
        if self.active_from < self.active_to:
            return str(local.date()) if self.active_from <= clock < self.active_to else None
        if clock >= self.active_from:
            return str(local.date())
        if clock < self.active_to:
            return str(local.date() - timedelta(days=1))
        return None


@dataclass(frozen=True)
class Observation:
    captured_at: datetime
    width: int
    height: int
    people_present: bool
    points: list[dict[str, float]]
    reliable: bool = True


class BoundaryPolicy:
    def __init__(self, margin_percent: float) -> None:
        self.margin_percent = margin_percent

    def occupied(self, polygon: list[list[float]], observation: Observation, previous: bool) -> bool | None:
        if not observation.reliable:
            return None
        if not observation.people_present:
            return False
        if not observation.points:
            return None
        if any(contains(point, polygon) for point in observation.points):
            return True
        if not previous:
            return False
        vertices = [(x * observation.width, y * observation.height) for x, y in polygon]
        margin = self._margin(vertices)
        return any(self._distance(point, vertices, observation) <= margin for point in observation.points)

    def _margin(self, vertices: list[tuple[float, float]]) -> float:
        xs, ys = zip(*vertices)
        return min(max(xs) - min(xs), max(ys) - min(ys)) * self.margin_percent / 100

    @staticmethod
    def _distance(point: dict[str, float], vertices: list[tuple[float, float]], observation: Observation) -> float:
        x, y = point["x"] * observation.width, point["y"] * observation.height
        distances = []
        for index, (ax, ay) in enumerate(vertices):
            bx, by = vertices[index - 1]
            dx, dy = bx - ax, by - ay
            fraction = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
            distances.append(hypot(x - ax - fraction * dx, y - ay - fraction * dy))
        return min(distances)


class ZoneEvaluator:
    def __init__(self, boundary: BoundaryPolicy, exit_confirmation_frames: int) -> None:
        self.boundary = boundary
        self.exit_confirmation_frames = exit_confirmation_frames

    def evaluate(
        self, polygon: list[list[float]], rules: list[RuleSpec], state: dict[str, Any],
        observation: Observation, *, allow_alert: bool = True,
    ) -> list[str]:
        windows = {rule.id: window for rule in rules if (window := rule.window(observation.captured_at)) is not None}
        previous_windows = state.get("windows", {})
        if not any(previous_windows.get(key) == window for key, window in windows.items()):
            state.clear()
        state["windows"] = windows
        occupied = self.boundary.occupied(polygon, observation, state.get("occupied", False))
        if not windows or occupied is None:
            state.pop("timers", None)
            state.pop("outside_frames", None)
            return []
        if not occupied and state.get("occupied", False):
            outside_frames = state.get("outside_frames", 0) + 1
            if outside_frames < self.exit_confirmation_frames:
                state["outside_frames"] = outside_frames
                state.pop("timers", None)
                return []
        state.pop("outside_frames", None)
        self._transition(state, occupied)
        if not allow_alert:
            # Suppressed occupancy episodes must not fire once the cooldown expires.
            state["suppressed"] = True
        if state.get("suppressed", False):
            return []
        alarm_windows = {rule.id: windows[rule.id] for rule in rules if rule.id in windows and (rule.trigger == "enter") == occupied}
        previous_alarm = state.get("alarm_windows", {})
        if state.get("alarmed") and not any(previous_alarm.get(key) == window for key, window in alarm_windows.items()):
            state["alarmed"] = False
        matched = self._matched_rules(rules, windows, previous_windows, state, observation.captured_at)
        if matched:
            state["alarmed"] = True
        state["alarm_windows"] = alarm_windows if state.get("alarmed") else {}
        return matched

    @staticmethod
    def _transition(state: dict[str, Any], occupied: bool) -> None:
        if state.get("occupied") != occupied:
            state["timers"] = {}
            state["alarmed"] = False
            state.pop("alarm_windows", None)
            state.pop("suppressed", None)
        if occupied:
            state["was_occupied"] = True
        state["occupied"] = occupied

    @staticmethod
    def _matched_rules(rules: list[RuleSpec], windows: dict[str, str], old_windows: dict[str, str], state: dict[str, Any], now: datetime) -> list[str]:
        timers = state.setdefault("timers", {})
        matched = []
        for rule in rules:
            active = rule.id in windows
            expected = rule.trigger == "enter"
            eligible = active and state["occupied"] == expected and (expected or state.get("was_occupied", False))
            if not eligible or old_windows.get(rule.id) != windows.get(rule.id):
                timers.pop(rule.id, None)
            if not eligible or state.get("alarmed", False):
                continue
            started = datetime.fromisoformat(timers.setdefault(rule.id, now.isoformat()))
            if (now - started).total_seconds() >= rule.hold_seconds:
                matched.append(rule.id)
        return matched


def utc_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)
