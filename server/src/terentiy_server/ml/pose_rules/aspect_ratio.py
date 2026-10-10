"""Правило горизонтального положения по соотношению сторон bbox."""

from __future__ import annotations

from dataclasses import dataclass

from terentiy_server.ml.rule_interfaces import PoseRule, RuleContext, RuleResult, measured_result


@dataclass(frozen=True)
class AspectRatioPositionRule(PoseRule):
    minimum_ratio: float
    stage: str = "confirmation"
    weight: float = 1.0

    def evaluate(self, context: RuleContext) -> RuleResult:
        x1, y1, x2, y2 = context.current.bbox_xyxy
        height = y2 - y1
        ratio = (x2 - x1) / height if height > 0 else 0.0
        return measured_result(rule="aspect_ratio", stage=self.stage, value=ratio, unit="ratio",
                               threshold=self.minimum_ratio, weight=self.weight,
                               parameters={"minimum_ratio": self.minimum_ratio})
