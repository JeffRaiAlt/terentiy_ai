from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from terentiy_server.ml.analyzer import (ServerFrameAnalyzer, _Track,
                                         _configuration_fingerprint, _configuration_snapshot)
from terentiy_server.ml.fall_rules import AngularVelocityFallRule, FallRuleConfig, HipDownwardSpeedFallRule
from terentiy_server.ml.frame_report import FrameRuleEvaluator, TrackFrameReport
from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.pose_rules import (AspectRatioPositionRule, BodyOrientationPositionRule,
                                           HipBelowBaselineRule, MinimumKeypointConfidenceRule, MinimumKeypointSpanRule,
                                           LowerBodyAtUpperBodyLevelRule, LyingPositionRule, has_minimum_keypoint_span)
from terentiy_server.ml.providers import PersonCandidate, PoseCandidate, ProviderKeypoint
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation, PoseRule, RuleContext, RuleResult


BASE_TIME = datetime(2026, 9, 24, tzinfo=timezone.utc)


class StubFrameRuleEvaluator:
    """Управляемый evaluator для state-machine тестов без реальных правил."""

    def __init__(self, candidate, confirmation) -> None:
        self.candidate = candidate
        self.confirmation = confirmation

    def evaluate(self, current, history, candidate_baseline=None) -> TrackFrameReport:
        report = self.evaluate_candidate(current, history)
        return self.complete(report, self.evaluate_confirmation(current, history, candidate_baseline))

    def evaluate_candidate(self, current, history) -> TrackFrameReport:
        candidate_results = tuple(self.candidate(current, history))
        return TrackFrameReport(
            current.track_id,
            sum(result.score * result.weight for result in candidate_results),
            0.0,
            candidate_results,
        )

    def evaluate_confirmation(self, current, history, candidate_baseline=None):
        return tuple(self.confirmation(current, history))

    @staticmethod
    def complete(report, confirmation_results) -> TrackFrameReport:
        confirmation_results = tuple(confirmation_results)
        return replace(
            report,
            confirmation_score=sum(result.score * result.weight for result in confirmation_results),
            rule_results=report.rule_results + confirmation_results,
        )


def observation(*, seconds: int, bbox: tuple[float, float, float, float] = (0, 0, 100, 100), shoulder: tuple[float, float] = (50, 10), hip: tuple[float, float] = (50, 90)) -> PoseObservation:
    return PoseObservation(
        BASE_TIME + timedelta(seconds=seconds), 1, bbox,
        (Keypoint("left_shoulder", *shoulder, 0.9), Keypoint("right_shoulder", *shoulder, 0.9), Keypoint("left_hip", *hip, 0.9), Keypoint("right_hip", *hip, 0.9)),
    )


def context(current: PoseObservation, history: tuple[PoseObservation, ...]) -> RuleContext:
    return RuleContext(current, history, 0.5)


def observation_at_angle(*, seconds: float, angle_degrees: float) -> PoseObservation:
    radians = math.radians(angle_degrees)
    return observation(
        seconds=seconds,
        shoulder=(50, 10),
        hip=(50 + 100 * math.sin(radians), 10 + 100 * math.cos(radians)),
    )


def vertical_observation(*, seconds: float, hip_y: float, torso_length: float = 80) -> PoseObservation:
    return observation(seconds=seconds, shoulder=(50, hip_y - torso_length), hip=(50, hip_y))


class PoseRuleTests(unittest.TestCase):
    def test_confirmation_must_hold_for_configured_duration(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5

        first = analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])
        early = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=0.4), [observation(seconds=1.4)],
        )
        held = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=0.5), [observation(seconds=1.5)],
        )

        self.assertEqual("candidate", first["status"])
        self.assertEqual("candidate", early["status"])
        self.assertTrue(held["detected"])
        self.assertEqual(0.5, held["confirmation_duration_seconds"])

    def test_confirmation_timer_resets_when_score_drops(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        passed = RuleResult("lying", "confirmation", 1, "ratio", 1, True, 0, 1, 1)
        failed = RuleResult("lying", "confirmation", 0, "ratio", 1, False, -1, 0, 1)

        analyzer._rule_evaluator.confirmation = lambda current, history: [passed]
        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [failed]
        analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.25), [observation(seconds=1.25)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [passed]
        restarted = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=0.75), [observation(seconds=1.75)],
        )

        self.assertEqual("candidate", restarted["status"])
        self.assertEqual(0.0, restarted["confirmation_duration_seconds"])

    def test_confirmation_timer_allows_short_failed_confirmation_gap(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        analyzer.rules.confirmation_max_failed_confirmation_gap_seconds = 0.1
        passed = RuleResult("lying", "confirmation", 1, "ratio", 1, True, 0, 1, 1)
        missing_axis = RuleResult(
            "terminal_body_angle", "confirmation", None, "deg", 55, False, None, 0, 1,
            skip_reason="no_body_axis",
        )
        failed = RuleResult("lying_position", "confirmation", None, "boolean", 1, False, None, 0, 0,
                            skip_reason="insufficient_pose_evidence")

        analyzer._rule_evaluator.confirmation = lambda current, history: [passed]
        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [missing_axis, failed]
        gap = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.04), [observation(seconds=1.04)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [passed]
        analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.08), [observation(seconds=1.08)])
        restored = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.5), [observation(seconds=1.5)])

        self.assertEqual("insufficient_pose_evidence", gap["track_reports"][0]["confirmation_wait_reason"])
        self.assertEqual(0.04, gap["track_reports"][0]["confirmation_missing_gap_seconds"])
        self.assertTrue(restored["detected"])

    def test_confirmation_accepts_axis_and_hip_branch_when_bbox_is_not_horizontal(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        vertical_bbox = RuleResult("aspect_ratio", "confirmation", 0.8, "ratio", 1.2, False, -0.3, 0.67, 1)
        horizontal_body = RuleResult("terminal_body_angle", "confirmation", 80, "deg", 55, True, 0.45, 1, 1)
        hip_dropped = RuleResult("hip_below_baseline", "confirmation", 0.4, "bbox_height", 0.2, True, 1, 1, 1)
        lying_position = RuleResult(
            "lying_position", "confirmation", 1, "boolean", 1, True, 0, 1, 0,
            parameters={"reason": "axis_horizontal_and_hip_dropped"},
        )
        analyzer._rule_evaluator.confirmation = lambda current, history: [
            vertical_bbox, horizontal_body, hip_dropped, lying_position,
        ]

        result = analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])

        self.assertEqual("fall_confirmed", result["status"])
        self.assertTrue(result["detected"])
        self.assertEqual(
            "axis_horizontal_and_hip_dropped",
            result["track_reports"][0]["rule_results"][-1]["parameters"]["reason"],
        )

    def test_missing_legs_are_unknown_even_with_a_measured_vertical_axis(self) -> None:
        baseline = observation(seconds=0, bbox=(0, 0, 100, 200), hip=(50, 50))
        current = PoseObservation(BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 200), (
            Keypoint("left_shoulder", 40, 40, 0.9), Keypoint("right_shoulder", 60, 40, 0.9),
            Keypoint("left_hip", 40, 140, 0.9), Keypoint("right_hip", 60, 140, 0.9),
        ))
        result = LyingPositionRule(1.2, 55, 0.2).evaluate(
            RuleContext(current, (baseline, current), 0.5, candidate_baseline=baseline))
        self.assertIsNone(result.value)
        self.assertFalse(result.passed)
        self.assertEqual("insufficient_pose_evidence", result.skip_reason)
        self.assertIn("lower_body_at_upper_body_level", result.parameters["unavailable_rules"])

    def test_observed_nonlying_pose_is_negative_not_unknown(self) -> None:
        baseline = observation(seconds=0, hip=(50, 50))
        current = observation(seconds=1, hip=(50, 50))
        result = LyingPositionRule(1.2, 55, 0.2).evaluate(
            RuleContext(current, (baseline, current), 0.5, candidate_baseline=baseline))
        # A measured lack of hip drop rules out both pose-dependent branches,
        # even if the lower limbs are absent.
        self.assertEqual(0, result.value)
        self.assertEqual("negative", result.parameters["evidence_state"])

    def test_unknown_pose_never_starts_or_confirms_a_fall(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        unknown = RuleResult("lying_position", "confirmation", None, "boolean", 1, False, None, 0, 0,
                             skip_reason="insufficient_pose_evidence")
        score = RuleResult("hip_below_baseline", "confirmation", 1, "ratio", 1, True, 0, 1, 1)
        analyzer._rule_evaluator.confirmation = lambda current, history: [score, unknown]
        for seconds in (0, 0.25, 0.5, 1):
            result = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=seconds), [observation(seconds=seconds)])
            self.assertFalse(result["detected"])
            self.assertIsNone(result["track_reports"][0]["confirmation_started_at"])

    def test_missing_leg_evidence_preserves_only_a_short_existing_timer(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        analyzer.rules.confirmation_max_missing_observation_seconds = 0.3
        positive = RuleResult("lying_position", "confirmation", 1, "boolean", 1, True, 0, 1, 1)
        unknown = replace(positive, value=None, passed=False, score=0, skip_reason="insufficient_pose_evidence")
        analyzer._rule_evaluator.confirmation = lambda current, history: [positive]
        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=0)])
        analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.4), [observation(seconds=0.4)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [unknown]
        gap = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.55), [observation(seconds=0.55)])
        self.assertFalse(gap["detected"])
        self.assertEqual("insufficient_pose_evidence", gap["track_reports"][0]["confirmation_wait_reason"])
        analyzer._rule_evaluator.confirmation = lambda current, history: [positive]
        restored = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.6), [observation(seconds=0.6)])
        self.assertTrue(restored["detected"])

    def test_long_unknown_gap_expires_even_if_next_call_has_positive_evidence(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        analyzer.rules.confirmation_max_missing_observation_seconds = 0.3
        positive = RuleResult("lying_position", "confirmation", 1, "boolean", 1, True, 0, 1, 1)
        unknown = replace(positive, value=None, passed=False, score=0, skip_reason="insufficient_pose_evidence")
        analyzer._rule_evaluator.confirmation = lambda current, history: [positive]
        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=0)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [unknown]
        analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.25), [observation(seconds=0.25)])
        analyzer._rule_evaluator.confirmation = lambda current, history: [positive]
        restored = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.6), [observation(seconds=0.6)])
        self.assertFalse(restored["detected"])
        self.assertEqual(0, restored["track_reports"][0]["confirmation_duration_seconds"])

    def test_explicit_negative_resets_even_if_another_measurement_is_missing(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        positive = RuleResult("lying_position", "confirmation", 1, "boolean", 1, True, 0, 1, 1)
        analyzer._rule_evaluator.confirmation = lambda current, history: [positive]
        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=0)])
        negative = replace(positive, value=0, passed=False, score=0)
        missing_axis = RuleResult("terminal_body_angle", "confirmation", None, "deg", 55, False, None, 0, 1,
                                  skip_reason="no_body_axis")
        analyzer._rule_evaluator.confirmation = lambda current, history: [negative, missing_axis]
        result = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.04), [observation(seconds=0.04)])
        self.assertIsNone(result["track_reports"][0]["confirmation_started_at"])
        self.assertEqual("lying_failed", result["track_reports"][0]["confirmation_reset_reason"])

    def test_confirmation_requires_explicit_lying_position(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        horizontal_bbox = RuleResult("aspect_ratio", "confirmation", 1.4, "ratio", 1.2, True, 0.17, 1, 1)
        not_lying = RuleResult("lying_position", "confirmation", 0, "boolean", 1, False, -1, 0, 0)
        analyzer._rule_evaluator.confirmation = lambda current, history: [horizontal_bbox, not_lying]

        result = analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])

        self.assertEqual("candidate", result["status"])
        self.assertFalse(result["detected"])
        self.assertEqual("lying_failed", result["track_reports"][0]["confirmation_reset_reason"])

    def test_confirmation_timer_survives_a_short_missing_observation(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        analyzer.rules.confirmation_max_missing_observation_seconds = 0.3

        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=0)])
        missing = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.25), [])
        restored = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=0.5), [observation(seconds=0.5)],
        )

        self.assertEqual("missing_observation", missing["track_reports"][0]["confirmation_wait_reason"])
        self.assertEqual(0.25, missing["track_reports"][0]["confirmation_missing_gap_seconds"])
        self.assertTrue(restored["detected"])
        self.assertEqual(0.5, restored["confirmation_duration_seconds"])

    def test_confirmation_timer_resets_after_missing_observation_timeout(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.confirmation_minimum_duration_seconds = 0.5
        analyzer.rules.confirmation_max_missing_observation_seconds = 0.3

        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=0)])
        timed_out = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=0.31), [])
        restored = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=0.5), [observation(seconds=0.5)],
        )

        self.assertEqual("missing_observation_timeout", timed_out["track_reports"][0]["confirmation_reset_reason"])
        self.assertEqual("candidate", restored["status"])
        self.assertEqual(0.0, restored["confirmation_duration_seconds"])

    def test_hip_drop_uses_fixed_candidate_baseline_only(self) -> None:
        baseline = observation(seconds=0, bbox=(0, 0, 100, 100), hip=(50, 50))
        unrelated_outlier = observation(seconds=1, bbox=(0, 0, 100, 20), hip=(50, 0))
        current = observation(seconds=2, bbox=(0, 0, 100, 100), hip=(50, 90))
        rule_context = RuleContext(
            current, (baseline, unrelated_outlier, current), 0.5, 0.15,
            candidate_baseline=baseline,
        )

        result = HipBelowBaselineRule(0.2).evaluate(rule_context)

        self.assertAlmostEqual(0.4, result.value)
        self.assertTrue(result.passed)

    def test_candidate_baseline_does_not_move_when_candidate_is_extended(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        baseline = observation(seconds=0, hip=(50, 40))
        first_candidate = observation(seconds=1, hip=(50, 60))
        later_candidate = observation(seconds=2, hip=(50, 80))
        analyzer._tracks["agent"][1].observations.extend((baseline, first_candidate))
        analyzer._rule_evaluator.confirmation = lambda current, history: [
            RuleResult("lying", "confirmation", 0, "ratio", 1, False, -1, 0, 1)
        ]

        analyzer._detect_fall("agent", BASE_TIME, [first_candidate])
        analyzer._tracks["agent"][1].observations.append(later_candidate)
        analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=1), [later_candidate])

        self.assertEqual(baseline, analyzer._candidate_baselines[("agent", 1)])

    def test_configuration_fingerprint_covers_rule_pose_and_tracking_inputs(self) -> None:
        rules = FallRuleConfig.from_file(Path(__file__).resolve().parents[1] / "config" / "fall-rules.toml")
        config = SimpleNamespace(
            pose=SimpleNamespace(confidence_threshold=0.25, keypoint_confidence_threshold=0.5),
            tracking_history_seconds=15.0,
            tracking_iou_threshold=0.2,
            tracking_max_consecutive_pose_misses=4,
            fall_cooldown_seconds=30.0,
        )
        snapshot = _configuration_snapshot(config, rules)
        fingerprint = _configuration_fingerprint(snapshot)

        self.assertEqual(rules.angular_weight, snapshot["rules"]["angular_weight"])
        self.assertEqual(0.5, snapshot["pose"]["keypoint_confidence_threshold"])
        self.assertEqual(15.0, snapshot["tracking"]["history_seconds"])
        self.assertEqual(0.2, snapshot["tracking"]["iou_threshold"])
        self.assertEqual(4, snapshot["disappearance"]["max_consecutive_pose_misses"])

        changes = (
            ("rules", "angular_weight", 0.75),
            ("pose", "keypoint_confidence_threshold", 0.6),
            ("tracking", "iou_threshold", 0.3),
            ("disappearance", "max_consecutive_pose_misses", 5),
        )
        for section, name, value in changes:
            changed = deepcopy(snapshot)
            changed[section][name] = value
            self.assertNotEqual(fingerprint, _configuration_fingerprint(changed))

    def test_rule_config_uses_float_score_thresholds_and_configured_weights(self) -> None:
        rules = FallRuleConfig.from_file(Path(__file__).resolve().parents[1] / "config" / "fall-rules.toml")
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.rules = rules

        candidate_weights = [rule.weight for rule in analyzer._create_candidate_rules()]
        confirmation_weights = [rule.weight for rule in analyzer._create_confirmation_rules()]

        self.assertIsInstance(rules.minimum_candidate_score, float)
        self.assertIsInstance(rules.minimum_confirmation_score, float)
        self.assertEqual(
            [rules.orientation_weight, rules.vertical_weight, rules.angular_weight],
            candidate_weights,
        )
        self.assertEqual(
            [rules.aspect_weight, rules.terminal_body_angle_weight,
             rules.hip_below_baseline_weight, rules.head_at_hip_weight, rules.lower_body_weight, 0.0],
            confirmation_weights,
        )

    def test_rule_config_rejects_weight_above_one(self) -> None:
        source = Path(__file__).resolve().parents[1] / "config" / "fall-rules.toml"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fall-rules.toml"
            path.write_text(source.read_text(encoding="utf-8").replace("weight = 1.0", "weight = 1.1", 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "weights must be between 0 and 1"):
                FallRuleConfig.from_file(path)

    def test_candidate_state_uses_fractional_score_threshold(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer.rules.minimum_candidate_score = 0.75
        below_threshold = RuleResult("motion", "candidate", 1, "ratio", 1, True, 0, 0.7, 1)
        analyzer._rule_evaluator.candidate = lambda current, history: [below_threshold]

        result = analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])

        self.assertEqual("not_candidate", result["status"])
        self.assertEqual(0.7, result["track_reports"][0]["candidate_score"])
        self.assertEqual(0.75, result["track_reports"][0]["minimum_candidate_score"])

    def test_failed_rule_score_does_not_contribute_to_decision_sum(self) -> None:
        near_threshold = RuleResult("motion", "candidate", 0.99, "ratio", 1, False, -0.01, 0.99, 1)
        passed = RuleResult("position", "confirmation", 1, "ratio", 1, True, 0, 1, 1)
        evaluator = FrameRuleEvaluator(
            (SimpleNamespace(evaluate=lambda context: near_threshold),),
            (SimpleNamespace(evaluate=lambda context: near_threshold), SimpleNamespace(evaluate=lambda context: passed)),
            0.5, 0.15,
        )

        candidate = evaluator.evaluate_candidate(observation(seconds=1), ())
        completed = evaluator.complete(candidate, evaluator.evaluate_confirmation(observation(seconds=1), (), None))

        self.assertEqual(0.0, candidate.candidate_score)
        self.assertEqual(1.0, completed.confirmation_score)

    def test_quality_rules_return_measured_rule_results(self) -> None:
        current = observation(seconds=1)

        confidence = MinimumKeypointConfidenceRule(0.5).evaluate(context(current, (current,)))
        initial_span = MinimumKeypointSpanRule(100, 20).evaluate(context(current, (current,)))
        tracked_span = MinimumKeypointSpanRule(100, 20).evaluate(
            context(current, (observation(seconds=0), current)),
        )

        self.assertEqual("quality", confidence.stage)
        self.assertEqual(0.9, confidence.value)
        self.assertEqual(0.5, confidence.threshold)
        self.assertTrue(confidence.passed)
        self.assertEqual("initial", initial_span.parameters["threshold_mode"])
        self.assertEqual(100, initial_span.threshold)
        self.assertFalse(initial_span.passed)
        self.assertEqual("tracked", tracked_span.parameters["threshold_mode"])
        self.assertEqual(20, tracked_span.threshold)
        self.assertTrue(tracked_span.passed)

    def test_frame_evaluator_includes_quality_results_without_adding_to_scores(self) -> None:
        quality = RuleResult("quality", "quality", 2, "px", 1, True, 1, 1, 100)
        candidate = RuleResult("motion", "candidate", 1, "ratio", 1, True, 0, 0.5, 2)
        evaluator = FrameRuleEvaluator(
            (SimpleNamespace(evaluate=lambda context: candidate),), (), 0.5, 0.15,
            (SimpleNamespace(evaluate=lambda context: quality),),
        )

        report = evaluator.evaluate(observation(seconds=1), ())

        self.assertEqual((quality,), report.quality_results)
        self.assertEqual((quality, candidate), report.rule_results)
        self.assertEqual(1.0, report.candidate_score)

    def test_frame_evaluator_calls_all_rules_and_builds_typed_report(self) -> None:
        candidate = RuleResult("motion", "candidate", 1, "ratio", 1, True, 0, 0.5, 2)
        confirmation = RuleResult("lying", "confirmation", 1, "ratio", 1, True, 0, 0.75, 3)
        calls: list[str] = []

        candidate_rule = SimpleNamespace(evaluate=lambda context: calls.append("candidate") or candidate)
        confirmation_rule = SimpleNamespace(evaluate=lambda context: calls.append("confirmation") or confirmation)
        evaluator = FrameRuleEvaluator((candidate_rule,), (confirmation_rule,), 0.5, 0.15)

        report = evaluator.evaluate(observation(seconds=1), ())

        self.assertIsInstance(report, TrackFrameReport)
        self.assertEqual(["candidate", "confirmation"], calls)
        self.assertEqual((candidate, confirmation), report.rule_results)
        self.assertEqual(1.0, report.candidate_score)
        self.assertEqual(2.25, report.confirmation_score)

    def test_keypoint_span_uses_keypoint_bbox_diagonal_not_x_span_only(self) -> None:
        vertical = PoseCandidate(None, 0.9, (
            ProviderKeypoint("left_shoulder", 10, 10, 0.9),
            ProviderKeypoint("left_hip", 10, 30, 0.9),
        ))

        self.assertTrue(has_minimum_keypoint_span(vertical, 20))
        self.assertFalse(has_minimum_keypoint_span(vertical, 20.1))

    def test_body_angle_rejects_mixed_left_right_keypoint_pair(self) -> None:
        mixed = PoseObservation(
            BASE_TIME, 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", -20, 0, 0.9), Keypoint("right_hip", 15, 50, 0.9)),
        )
        both_sides = PoseObservation(
            BASE_TIME, 1, (0, 0, 100, 100),
            (
                Keypoint("left_shoulder", -20, 0, 0.9), Keypoint("left_hip", -15, 50, 0.9),
                Keypoint("right_shoulder", 20, 0, 0.9), Keypoint("right_hip", 15, 50, 0.9),
            ),
        )

        self.assertIsNone(body_angle(mixed, 0.5))
        self.assertEqual(0.0, body_angle(both_sides, 0.5))

    def test_body_angle_rejects_short_torso_and_normalizes_inverted_axis(self) -> None:
        short_torso = PoseObservation(
            BASE_TIME, 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", 50, 10, 0.9), Keypoint("left_hip", 50, 20, 0.9)),
        )
        inverted = PoseObservation(
            BASE_TIME, 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", 50, 90, 0.9), Keypoint("left_hip", 50, 10, 0.9)),
        )

        self.assertIsNone(body_angle(short_torso, 0.5, 0.15))
        self.assertEqual(0.0, body_angle(inverted, 0.5, 0.15))

    def test_keypoint_span_uses_lower_threshold_for_existing_track(self) -> None:
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(tracking_iou_threshold=0.2)
        analyzer.rules = SimpleNamespace(keypoint_span_initial_pixels=8, keypoint_span_tracked_pixels=4)
        analyzer._tracks = defaultdict(dict, {"agent": {1: _Track((0, 0, 100, 100), 0, deque())}})

        self.assertEqual((4, "MinimumKeypointSpanRule.tracked"), analyzer._keypoint_span_threshold("agent", (5, 5, 95, 95)))
        self.assertEqual((8, "MinimumKeypointSpanRule.initial"), analyzer._keypoint_span_threshold("agent", (200, 200, 300, 300)))

    def test_tracking_retention_uses_configured_consecutive_pose_misses(self) -> None:
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(
            tracking_iou_threshold=0.2, tracking_history_seconds=15,
            tracking_max_consecutive_pose_misses=2,
        )
        analyzer._tracks = defaultdict(dict, {"agent": {1: _Track((0, 0, 100, 100), 0, deque())}})
        analyzer._last_rule_time_by_agent = {}
        analyzer._last_fall_at = {}
        analyzer._next_track_id = 2
        item = SimpleNamespace(agent_id="agent", captured_at=BASE_TIME, source_video_started_at_seconds=None, source_video_offset_seconds=None)

        analyzer._build_observations(item, [])
        analyzer._build_observations(item, [])
        self.assertIn(1, analyzer._tracks["agent"])
        analyzer._build_observations(item, [])
        self.assertNotIn(1, analyzer._tracks["agent"])

    def test_visible_person_keeps_candidate_track_when_pose_is_missing(self) -> None:
        """Сбой pose не равен исчезновению человека из person detector."""
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(
            tracking_iou_threshold=0.2, tracking_history_seconds=15,
            tracking_max_consecutive_pose_misses=0,
        )
        analyzer._tracks = defaultdict(dict, {"agent": {1: _Track((0, 0, 100, 100), 0, deque())}})
        analyzer._last_rule_time_by_agent = {}
        analyzer._last_fall_at = {}
        analyzer._pending_candidates = {("agent", 1): BASE_TIME + timedelta(seconds=3)}
        analyzer._candidate_baselines = {}
        analyzer._disappeared_candidates = defaultdict(list)
        analyzer._next_track_id = 2
        item = SimpleNamespace(
            agent_id="agent", captured_at=BASE_TIME,
            source_video_started_at_seconds=None, source_video_offset_seconds=None,
        )

        analyzer._build_observations(
            item, [], [PersonCandidate((5, 5, 105, 105), 0.9)],
        )

        self.assertIn(1, analyzer._tracks["agent"])
        self.assertEqual(0, analyzer._tracks["agent"][1].missed)
        self.assertEqual([], analyzer._disappeared_candidates["agent"])

    def test_candidate_track_disappears_when_person_and_pose_are_both_missing(self) -> None:
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(
            tracking_iou_threshold=0.2, tracking_history_seconds=15,
            tracking_max_consecutive_pose_misses=0,
        )
        analyzer._tracks = defaultdict(dict, {"agent": {1: _Track((0, 0, 100, 100), 0, deque())}})
        analyzer._last_rule_time_by_agent = {}
        analyzer._last_fall_at = {}
        analyzer._pending_candidates = {("agent", 1): BASE_TIME + timedelta(seconds=3)}
        analyzer._candidate_baselines = {}
        analyzer._disappeared_candidates = defaultdict(list)
        analyzer._next_track_id = 2
        item = SimpleNamespace(
            agent_id="agent", captured_at=BASE_TIME,
            source_video_started_at_seconds=None, source_video_offset_seconds=None,
        )

        analyzer._build_observations(item, [], [])

        self.assertNotIn(1, analyzer._tracks["agent"])
        self.assertEqual([1], analyzer._disappeared_candidates["agent"])

    def test_expired_candidate_is_not_confirmed_by_late_disappearance(self) -> None:
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(
            tracking_iou_threshold=0.2, tracking_history_seconds=15,
            tracking_max_consecutive_pose_misses=0,
        )
        analyzer._tracks = defaultdict(dict, {"agent": {1: _Track((0, 0, 100, 100), 0, deque())}})
        analyzer._last_rule_time_by_agent = {}
        analyzer._last_fall_at = {}
        analyzer._pending_candidates = {("agent", 1): BASE_TIME - timedelta(seconds=1)}
        analyzer._candidate_baselines = {}
        analyzer._disappeared_candidates = defaultdict(list)
        analyzer._next_track_id = 2
        item = SimpleNamespace(
            agent_id="agent", captured_at=BASE_TIME,
            source_video_started_at_seconds=None, source_video_offset_seconds=None,
        )

        analyzer._build_observations(item, [], [])

        self.assertNotIn(("agent", 1), analyzer._pending_candidates)
        self.assertEqual([], analyzer._disappeared_candidates["agent"])

    def test_all_rules_share_the_pose_rule_contract(self) -> None:
        rules = (AspectRatioPositionRule(1.2), BodyOrientationPositionRule(1.5, 55, 25, 8), LowerBodyAtUpperBodyLevelRule(0.2), LyingPositionRule(1.2, 55, 0.2), HipDownwardSpeedFallRule(1, 0.5, 0.15, 2), AngularVelocityFallRule(55, 1, 60))
        self.assertTrue(all(isinstance(rule, PoseRule) for rule in rules))

    def test_lying_position_reports_the_bbox_or_axis_and_hip_branch(self) -> None:
        baseline = observation(seconds=0, hip=(50, 0))
        axis_and_hip = observation_at_angle(seconds=1, angle_degrees=78)
        axis_result = LyingPositionRule(1.2, 55, 0.2).evaluate(
            RuleContext(axis_and_hip, (baseline, axis_and_hip), 0.5, candidate_baseline=baseline),
        )
        horizontal_bbox = observation(seconds=1, bbox=(0, 0, 140, 100))
        bbox_result = LyingPositionRule(1.2, 55, 0.2).evaluate(
            RuleContext(horizontal_bbox, (baseline, horizontal_bbox), 0.5, candidate_baseline=baseline),
        )

        self.assertTrue(axis_result.passed)
        self.assertEqual("axis_horizontal_and_hip_dropped", axis_result.parameters["reason"])
        self.assertTrue(bbox_result.passed)
        self.assertEqual("bbox_horizontal", bbox_result.parameters["reason"])

    def test_lower_body_at_upper_body_level_is_a_lying_position_branch(self) -> None:
        baseline = observation(seconds=0, hip=(50, 50))
        current = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100), (
                Keypoint("left_shoulder", 50, 20, 0.9), Keypoint("right_shoulder", 50, 20, 0.9),
                Keypoint("left_hip", 50, 80, 0.9), Keypoint("right_hip", 50, 80, 0.9),
                Keypoint("left_knee", 50, 15, 0.9),
            ),
        )
        rule_context = RuleContext(current, (baseline, current), 0.5, candidate_baseline=baseline)
        lower_body = LowerBodyAtUpperBodyLevelRule(0.2).evaluate(rule_context)
        lying = LyingPositionRule(1.2, 55, 0.2).evaluate(rule_context)

        self.assertTrue(lower_body.passed)
        self.assertEqual("left_knee", lower_body.parameters["lower_source"])
        self.assertTrue(lying.passed)
        self.assertEqual("lower_body_at_upper_body_level_and_hip_dropped", lying.parameters["reason"])

    def test_lower_body_rule_prioritizes_ankles_and_requires_both_when_available(self) -> None:
        baseline = observation(seconds=0, hip=(50, 50))
        current = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100), (
                Keypoint("left_shoulder", 50, 20, 0.9), Keypoint("right_shoulder", 50, 20, 0.9),
                Keypoint("left_knee", 50, 10, 0.9), Keypoint("left_ankle", 50, 15, 0.9),
                Keypoint("right_ankle", 50, 50, 0.9),
            ),
        )
        result = LowerBodyAtUpperBodyLevelRule(0.2).evaluate(
            RuleContext(current, (baseline, current), 0.5, candidate_baseline=baseline),
        )

        self.assertFalse(result.passed)
        self.assertEqual("both_ankle", result.parameters["lower_source_mode"])
        self.assertEqual("right_ankle", result.parameters["lower_source"])

    def test_counterfactual_rules_are_reported_without_a_candidate(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        no_candidate = RuleResult("motion", "candidate", 0, "ratio", 1, False, -1, 0, 1)
        analyzer._rule_evaluator.candidate = lambda current, history: [no_candidate]

        result = analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=0)])

        self.assertEqual("not_candidate", result["status"])
        self.assertEqual(
            ["counterfactual_confirmation"],
            [item["rule"] for item in result["track_reports"][0]["counterfactual_rule_results"]],
        )

    def test_position_rules_report_horizontal_pose_and_orientation_change(self) -> None:
        upright = observation(seconds=0)
        lying = observation(seconds=1, bbox=(0, 0, 140, 100), shoulder=(10, 50), hip=(90, 50))
        self.assertEqual(1.4, AspectRatioPositionRule(1.2).evaluate(context(lying, (upright, lying))).value)
        self.assertTrue(BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(lying, (upright, lying))).passed)

    def test_body_orientation_uses_seconds_not_number_of_observations(self) -> None:
        history = tuple(
            observation_at_angle(seconds=seconds, angle_degrees=angle)
            for seconds, angle in ((0, 0), (0.25, 10), (0.5, 25), (0.75, 40), (1, 45), (1.25, 50), (1.5, 55))
        )

        self.assertTrue(BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(history[-1], history)).passed)

    def test_body_orientation_requires_current_valid_angle(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 90))
        horizontal = observation(seconds=0.5, shoulder=(10, 50), hip=(90, 50))
        current_without_axis = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)),
        )

        self.assertEqual("no_body_axis", BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(current_without_axis, (upright, horizontal, current_without_axis))).skip_reason)

    def test_fall_rules_report_downward_and_angular_motion(self) -> None:
        upright = vertical_observation(seconds=0, hip_y=50)
        earlier = vertical_observation(seconds=0.5, hip_y=50)
        falling = vertical_observation(seconds=1, hip_y=90)
        rule_context = context(falling, (upright, earlier, falling))
        self.assertEqual(1.0, HipDownwardSpeedFallRule(0.5, 0.5, 0.1, 2).evaluate(rule_context).value)
        angular_falling = observation(seconds=1, shoulder=(10, 100), hip=(110, 100))
        self.assertEqual(90.0, AngularVelocityFallRule(55, 1, 60).evaluate(context(angular_falling, (upright, angular_falling))).value)

    def test_angular_speed_uses_peak_before_terminal_horizontal_pose(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 90))
        transition = observation(seconds=0.5, shoulder=(10, 50), hip=(90, 50))
        lying = observation(seconds=1, shoulder=(10, 50), hip=(90, 50))

        self.assertEqual(180.0, AngularVelocityFallRule(55, 1, 60).evaluate(context(lying, (upright, transition, lying))).value)

    def test_angular_speed_is_measured_below_terminal_angle(self) -> None:
        upright = observation_at_angle(seconds=0, angle_degrees=0)
        tilted = observation_at_angle(seconds=0.5, angle_degrees=40)

        result = AngularVelocityFallRule(55, 1, 60).evaluate(context(tilted, (upright, tilted)))

        self.assertAlmostEqual(80.0, result.value)
        self.assertFalse(result.passed)
        self.assertEqual("terminal_angle_below_threshold", result.skip_reason)
        self.assertAlmostEqual(40.0, result.parameters["terminal_angle_value"])

    def test_angular_speed_skips_low_confidence_transition_keypoints(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 90))
        blurred = PoseObservation(
            BASE_TIME + timedelta(seconds=0.25), 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)),
        )
        horizontal = observation(seconds=0.5, shoulder=(10, 50), hip=(90, 50))
        lying = observation(seconds=1, shoulder=(10, 50), hip=(90, 50))

        self.assertEqual(180.0, AngularVelocityFallRule(55, 1, 60).evaluate(context(lying, (upright, blurred, horizontal, lying))).value)

    def test_low_confidence_keypoints_do_not_vote(self) -> None:
        previous = observation(seconds=0)
        current = PoseObservation(BASE_TIME + timedelta(seconds=1), 1, (0, 0, 140, 100), (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)))
        self.assertEqual("no_body_axis", BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(current, (previous, current))).skip_reason)

    def test_vertical_speed_requires_both_confident_hips(self) -> None:
        previous = vertical_observation(seconds=0, hip_y=10)
        current = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100),
            (Keypoint("left_hip", 50, 100, 0.9),),
        )
        self.assertEqual("no_hips", HipDownwardSpeedFallRule(0.5, 1, 0.1, 2).evaluate(context(current, (previous, current))).skip_reason)

    def test_vertical_speed_uses_configured_history_interval_not_nearest_sample(self) -> None:
        earlier = vertical_observation(seconds=0, hip_y=10)
        nearest = vertical_observation(seconds=1, hip_y=80)
        current = vertical_observation(seconds=2, hip_y=210)
        self.assertEqual(1.25, HipDownwardSpeedFallRule(1, 2, 0.2, 2).evaluate(context(current, (earlier, nearest, current))).value)

    def test_vertical_speed_rejects_large_current_reference_scale_change(self) -> None:
        history = (
            vertical_observation(seconds=0, hip_y=10, torso_length=80),
            vertical_observation(seconds=0.5, hip_y=10, torso_length=100),
            vertical_observation(seconds=1, hip_y=240, torso_length=240),
            vertical_observation(seconds=1.5, hip_y=330, torso_length=80),
        )

        self.assertEqual("invalid_body_scale", HipDownwardSpeedFallRule(0.5, 0.5, 0.1, 2).evaluate(context(history[-1], history)).skip_reason)

    def test_cooldown_uses_real_time_and_is_scoped_to_track(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        virtual_first = observation(seconds=20)
        virtual_after_agent_restart = PoseObservation(
            datetime.fromtimestamp(15, tz=timezone.utc), 2, virtual_first.bbox_xyxy,
            virtual_first.keypoints,
        )
        event_at = BASE_TIME + timedelta(minutes=1)

        first = analyzer._detect_fall("agent", event_at, [virtual_first])
        other_person = analyzer._detect_fall(
            "agent", event_at + timedelta(seconds=1), [virtual_after_agent_restart]
        )
        duplicate = analyzer._detect_fall(
            "agent", event_at + timedelta(seconds=2), [virtual_first]
        )

        self.assertTrue(first["detected"])
        self.assertTrue(other_person["detected"])
        self.assertEqual("cooldown", duplicate["status"])

    def test_disappearance_confirmation_respects_track_cooldown(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer._last_fall_at[("agent", 1)] = BASE_TIME
        analyzer._disappeared_candidates["agent"] = [1]

        duplicate = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=2), [],
        )

        self.assertFalse(duplicate["detected"])
        self.assertEqual("cooldown", duplicate["status"])
        self.assertEqual(BASE_TIME, analyzer._last_fall_at[("agent", 1)])

    def test_disappearance_after_cooldown_creates_a_new_fall(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        analyzer._last_fall_at[("agent", 1)] = BASE_TIME
        analyzer._disappeared_candidates["agent"] = [1]
        event_at = BASE_TIME + timedelta(seconds=31)

        result = analyzer._detect_fall("agent", event_at, [])

        self.assertTrue(result["detected"])
        self.assertEqual("fall_confirmed", result["status"])
        self.assertEqual(event_at, analyzer._last_fall_at[("agent", 1)])

    def test_visible_person_does_not_confirm_disappeared_candidate(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        candidate_key = ("agent", 1)
        analyzer._pending_candidates[candidate_key] = BASE_TIME + timedelta(seconds=3)
        analyzer._tracks["agent"][1].missed = analyzer.config.tracking_max_consecutive_pose_misses

        item = SimpleNamespace(
            agent_id="agent", captured_at=BASE_TIME + timedelta(seconds=1),
            source_video_started_at_seconds=None, source_video_offset_seconds=None,
        )
        observations = analyzer._build_observations(
            item, [], [PersonCandidate((200, 0, 300, 100), 0.9)],
        )
        result = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=1), observations)

        self.assertFalse(result["detected"])
        self.assertNotIn("agent", analyzer._disappeared_candidates)

    def test_candidate_is_confirmed_by_a_later_lying_frame(self) -> None:
        """Динамический candidate должен жить дольше одного кадра движения."""
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        current = observation(seconds=1)
        passed_candidate = RuleResult("motion", "candidate", 1, "ratio", 1, True, 0, 1, 1)
        quiet_candidate = RuleResult("motion", "candidate", 0, "ratio", 1, False, -1, 0, 1)
        not_lying = RuleResult("lying", "confirmation", 0, "ratio", 1, False, -1, 0, 1)
        lying = RuleResult("lying", "confirmation", 1, "ratio", 1, True, 0, 1, 1)

        analyzer._rule_evaluator.candidate = lambda current, history: [passed_candidate]
        analyzer._rule_evaluator.confirmation = lambda current, history: [not_lying]
        candidate = analyzer._detect_fall("agent", BASE_TIME, [current])

        analyzer._rule_evaluator.candidate = lambda current, history: [quiet_candidate]
        analyzer._rule_evaluator.confirmation = lambda current, history: [lying]
        confirmed = analyzer._detect_fall(
            "agent", BASE_TIME + timedelta(seconds=1), [observation(seconds=2)],
        )

        self.assertEqual("candidate", candidate["status"])
        self.assertTrue(confirmed["detected"])
        self.assertEqual("fall_confirmed", confirmed["status"])
        self.assertFalse(confirmed["track_reports"][0]["candidate_started_now"])
        self.assertTrue(confirmed["track_reports"][0]["candidate_was_pending"])
        self.assertNotIn(("agent", 1), analyzer._pending_candidates)

    def test_all_tracks_are_evaluated_before_selecting_frame_decision(self) -> None:
        """Первый candidate не должен скрывать подтверждённое падение второго человека."""
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        candidate = RuleResult("motion", "candidate", 1, "ratio", 1, True, 0, 1, 1)
        not_lying = RuleResult("lying", "confirmation", 0, "ratio", 1, False, -1, 0, 1)
        lying = RuleResult("lying", "confirmation", 1, "ratio", 1, True, 0, 1, 1)
        evaluated: list[tuple[int, int | None]] = []

        analyzer._rule_evaluator.candidate = lambda current, history: [candidate]
        def evaluate_confirmation(current, history, candidate_baseline):
            evaluated.append((current.track_id, candidate_baseline.track_id if candidate_baseline else None))
            return [not_lying if current.track_id == 1 else lying]
        analyzer._rule_evaluator.evaluate_confirmation = evaluate_confirmation

        result = analyzer._detect_fall(
            "agent", BASE_TIME,
            [observation(seconds=1), replace(observation(seconds=1), track_id=2)],
        )

        # Для каждого человека считаются результат для state machine и
        # counterfactual-результат с закреплённым baseline для диагностики.
        self.assertEqual([(1, None), (1, 1), (2, None), (2, 2)], evaluated)
        self.assertTrue(result["detected"])
        self.assertEqual(2, result["track_id"])
        self.assertEqual([1, 2], [item["track_id"] for item in result["track_reports"]])
        self.assertEqual(["candidate", "fall_confirmed"], [item["status"] for item in result["track_reports"]])
        self.assertEqual(
            [["counterfactual_lying"], ["counterfactual_lying"]],
            [[rule["rule"] for rule in item["counterfactual_rule_results"]] for item in result["track_reports"]],
        )

    def test_candidate_expires_before_a_late_confirmation(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        passed_candidate = RuleResult("motion", "candidate", 1, "ratio", 1, True, 0, 1, 1)
        quiet_candidate = RuleResult("motion", "candidate", 0, "ratio", 1, False, -1, 0, 1)
        not_lying = RuleResult("lying", "confirmation", 0, "ratio", 1, False, -1, 0, 1)
        lying = RuleResult("lying", "confirmation", 1, "ratio", 1, True, 0, 1, 1)

        analyzer._rule_evaluator.candidate = lambda current, history: [passed_candidate]
        analyzer._rule_evaluator.confirmation = lambda current, history: [not_lying]
        analyzer._detect_fall("agent", BASE_TIME, [observation(seconds=1)])

        analyzer._rule_evaluator.candidate = lambda current, history: [quiet_candidate]
        analyzer._rule_evaluator.confirmation = lambda current, history: [lying]
        late = analyzer._detect_fall("agent", BASE_TIME + timedelta(seconds=5), [observation(seconds=5)])

        self.assertEqual("not_candidate", late["status"])
        self.assertFalse(late["track_reports"][0]["candidate_active"])
        self.assertIsNone(late["track_reports"][0]["candidate_expires_at"])
        self.assertNotIn(("agent", 1), analyzer._pending_candidates)

    def test_timeline_rewind_clears_agent_tracks_and_cooldown(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        agent_id = "agent"
        analyzer._tracks[agent_id][1] = _Track((0, 0, 1, 1), 0, deque())
        analyzer._last_fall_at[(agent_id, 1)] = BASE_TIME
        analyzer._last_rule_time_by_agent[agent_id] = BASE_TIME + timedelta(seconds=20)

        analyzer._reset_rewound_agent_timeline(agent_id, BASE_TIME + timedelta(seconds=15))

        self.assertEqual({}, analyzer._tracks[agent_id])
        self.assertNotIn((agent_id, 1), analyzer._last_fall_at)

    def test_changed_virtual_source_clears_agent_tracks_and_cooldown(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        agent_id = "agent"
        analyzer._last_source_video_by_agent = {agent_id: "fall-01.mp4"}
        analyzer._tracks[agent_id][1] = _Track((0, 0, 1, 1), 0, deque())
        analyzer._last_fall_at[(agent_id, 1)] = BASE_TIME
        analyzer._pending_candidates[(agent_id, 1)] = BASE_TIME + timedelta(seconds=3)

        analyzer._reset_changed_virtual_source(SimpleNamespace(
            agent_id=agent_id,
            source_video_name="fall-02.mp4",
        ))

        self.assertEqual({}, analyzer._tracks[agent_id])
        self.assertNotIn((agent_id, 1), analyzer._last_fall_at)
        self.assertNotIn((agent_id, 1), analyzer._pending_candidates)
        self.assertEqual("fall-02.mp4", analyzer._last_source_video_by_agent[agent_id])

    def test_same_virtual_source_keeps_agent_tracks_and_cooldown(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        agent_id = "agent"
        analyzer._last_source_video_by_agent = {agent_id: "fall-01.mp4"}
        analyzer._tracks[agent_id][1] = _Track((0, 0, 1, 1), 0, deque())
        analyzer._last_fall_at[(agent_id, 1)] = BASE_TIME

        analyzer._reset_changed_virtual_source(SimpleNamespace(
            agent_id=agent_id,
            source_video_name="fall-01.mp4",
        ))

        self.assertIn(1, analyzer._tracks[agent_id])
        self.assertIn((agent_id, 1), analyzer._last_fall_at)

    @staticmethod
    def _fall_analyzer(cooldown_seconds: float) -> ServerFrameAnalyzer:
        """Создать минимальный analyzer для проверки state-only cooldown логики."""
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(
            fall_cooldown_seconds=cooldown_seconds,
            tracking_max_consecutive_pose_misses=4,
            tracking_iou_threshold=0.2,
            tracking_history_seconds=15,
        )
        analyzer.rules = SimpleNamespace(
            minimum_candidate_score=1.0, minimum_confirmation_score=1.0,
            track_disappearance_weight=1.0,
            confirmation_minimum_duration_seconds=0.0,
            confirmation_max_missing_observation_seconds=0.3,
            confirmation_max_failed_confirmation_gap_seconds=0.0,
            candidate_timeout_seconds=3,
        )
        analyzer._tracks = defaultdict(dict)
        analyzer._last_fall_at = {}
        analyzer._last_rule_time_by_agent = {}
        analyzer._pending_candidates = {}
        analyzer._candidate_baselines = {}
        analyzer._counterfactual_baselines = {}
        analyzer._confirmation_started_at = {}
        analyzer._confirmation_last_observed_at = {}
        analyzer._confirmation_continuity_events = defaultdict(list)
        analyzer._disappeared_candidates = defaultdict(list)
        candidate = RuleResult("candidate", "candidate", 1, "ratio", 1, True, 0, 1, 1)
        confirmation = RuleResult("confirmation", "confirmation", 1, "ratio", 1, True, 0, 1, 1)
        analyzer._rule_evaluator = StubFrameRuleEvaluator(
            lambda current, history: [candidate],
            lambda current, history: [confirmation],
        )
        for track_id in (1, 2):
            analyzer._tracks["agent"][track_id] = _Track(
                (0, 0, 100, 100), 0, deque(),
            )
        return analyzer
