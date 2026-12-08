"""Time settings shared by the dataset builder and its statistics report."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from math import floor, isclose, isfinite
from pathlib import Path


def complete_slots(duration_seconds: float, step_seconds: float) -> int:
    return floor(duration_seconds / step_seconds + 1e-9)


def history_intervals(history_seconds: float, step_seconds: float) -> int:
    if not isfinite(step_seconds) or step_seconds <= 0 or not isfinite(history_seconds) or history_seconds <= 0:
        raise ValueError("Step and history must be finite and positive")
    ratio = history_seconds / step_seconds
    count = round(ratio)
    if count < 1 or not isclose(ratio, count, rel_tol=0, abs_tol=1e-9):
        raise ValueError("History in seconds must be an integer multiple of the step")
    return count


@dataclass(frozen=True)
class WindowSettings:
    step_seconds: float = 0.5
    history_seconds: float = 2.0
    positive_seconds: float = 1.0
    candidate_steps_seconds: tuple[float, ...] = (0.25, 0.5, 1.0)

    def __post_init__(self) -> None:
        history_intervals(self.history_seconds, self.step_seconds)
        if not isfinite(self.positive_seconds) or self.positive_seconds <= 0:
            raise ValueError("Positive horizon must be finite and positive")
        if any(not isfinite(step) or step <= 0 for step in self.candidate_steps_seconds):
            raise ValueError("Candidate steps must be finite and positive")

    @classmethod
    def from_file(cls, config: Path) -> WindowSettings:
        with config.open("rb") as stream:
            data = tomllib.load(stream)
        windows = data.get("windows", {})
        if "candidate_steps_seconds" in windows:
            windows["candidate_steps_seconds"] = tuple(windows["candidate_steps_seconds"])
        return cls(**windows)
