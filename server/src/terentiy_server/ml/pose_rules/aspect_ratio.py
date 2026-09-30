"""Правило горизонтального положения по соотношению сторон bbox."""

from __future__ import annotations

from dataclasses import dataclass

from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext


@dataclass(frozen=True)
class AspectRatioPositionRule(PoseRule):
    minimum_ratio: float

    def evaluate(self, context: RuleContext) -> str | None:
        x1, y1, x2, y2 = context.current.bbox_xyxy
        height = y2 - y1
        ratio = (x2 - x1) / height if height > 0 else 0.0
        return f"aspect_ratio={ratio:.3f}" if ratio >= self.minimum_ratio else None
