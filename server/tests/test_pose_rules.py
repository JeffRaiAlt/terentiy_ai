from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import math
from types import SimpleNamespace
import unittest

from terentiy_server.ml.analyzer import ServerFrameAnalyzer, _Track
from terentiy_server.ml.fall_rules import AngularVelocityFallRule, HipDownwardSpeedFallRule
from terentiy_server.ml.pose_rules.geometry import body_angle
from terentiy_server.ml.pose_rules import AspectRatioPositionRule, BodyOrientationPositionRule, has_minimum_keypoint_span
from terentiy_server.ml.providers import PoseCandidate, ProviderKeypoint
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation, PoseRule, RuleContext


BASE_TIME = datetime(2026, 9, 24, tzinfo=timezone.utc)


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

    def test_all_rules_share_the_pose_rule_contract(self) -> None:
        rules = (AspectRatioPositionRule(1.2), BodyOrientationPositionRule(1.5, 55, 25, 8), HipDownwardSpeedFallRule(1, 0.5, 0.15, 2), AngularVelocityFallRule(55, 1, 60))
        self.assertTrue(all(isinstance(rule, PoseRule) for rule in rules))

    def test_position_rules_report_horizontal_pose_and_orientation_change(self) -> None:
        upright = observation(seconds=0)
        lying = observation(seconds=1, bbox=(0, 0, 140, 100), shoulder=(10, 50), hip=(90, 50))
        self.assertEqual("aspect_ratio=1.400", AspectRatioPositionRule(1.2).evaluate(context(lying, (upright, lying))))
        self.assertEqual("body_angle=90.0", BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(lying, (upright, lying))))

    def test_body_orientation_uses_seconds_not_number_of_observations(self) -> None:
        history = tuple(
            observation_at_angle(seconds=seconds, angle_degrees=angle)
            for seconds, angle in ((0, 0), (0.25, 10), (0.5, 25), (0.75, 40), (1, 45), (1.25, 50), (1.5, 55))
        )

        self.assertEqual(
            "body_angle=55.0",
            BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(history[-1], history)),
        )

    def test_body_orientation_requires_current_valid_angle(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 90))
        horizontal = observation(seconds=0.5, shoulder=(10, 50), hip=(90, 50))
        current_without_axis = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)),
        )

        self.assertIsNone(
            BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(
                context(current_without_axis, (upright, horizontal, current_without_axis))
            )
        )

    def test_fall_rules_report_downward_and_angular_motion(self) -> None:
        upright = vertical_observation(seconds=0, hip_y=50)
        earlier = vertical_observation(seconds=0.5, hip_y=50)
        falling = vertical_observation(seconds=1, hip_y=90)
        rule_context = context(falling, (upright, earlier, falling))
        self.assertEqual("hip_downward_speed=1.00body_axis_lengths/s >= 0.50body_axis_lengths/s", HipDownwardSpeedFallRule(0.5, 0.5, 0.1, 2).evaluate(rule_context))
        angular_falling = observation(seconds=1, shoulder=(10, 100), hip=(110, 100))
        self.assertEqual("angular_speed=90.0deg/s", AngularVelocityFallRule(55, 1, 60).evaluate(context(angular_falling, (upright, angular_falling))))

    def test_angular_speed_uses_peak_before_terminal_horizontal_pose(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 90))
        transition = observation(seconds=0.5, shoulder=(10, 50), hip=(90, 50))
        lying = observation(seconds=1, shoulder=(10, 50), hip=(90, 50))

        self.assertEqual(
            "angular_speed=180.0deg/s",
            AngularVelocityFallRule(55, 1, 60).evaluate(context(lying, (upright, transition, lying))),
        )

    def test_angular_speed_skips_low_confidence_transition_keypoints(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 90))
        blurred = PoseObservation(
            BASE_TIME + timedelta(seconds=0.25), 1, (0, 0, 100, 100),
            (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)),
        )
        horizontal = observation(seconds=0.5, shoulder=(10, 50), hip=(90, 50))
        lying = observation(seconds=1, shoulder=(10, 50), hip=(90, 50))

        self.assertEqual(
            "angular_speed=180.0deg/s",
            AngularVelocityFallRule(55, 1, 60).evaluate(context(lying, (upright, blurred, horizontal, lying))),
        )

    def test_low_confidence_keypoints_do_not_vote(self) -> None:
        previous = observation(seconds=0)
        current = PoseObservation(BASE_TIME + timedelta(seconds=1), 1, (0, 0, 140, 100), (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)))
        self.assertIsNone(BodyOrientationPositionRule(1.5, 55, 25, 8).evaluate(context(current, (previous, current))))

    def test_vertical_speed_requires_both_confident_hips(self) -> None:
        previous = vertical_observation(seconds=0, hip_y=10)
        current = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100),
            (Keypoint("left_hip", 50, 100, 0.9),),
        )
        self.assertIsNone(HipDownwardSpeedFallRule(0.5, 1, 0.1, 2).evaluate(context(current, (previous, current))))

    def test_vertical_speed_uses_configured_history_interval_not_nearest_sample(self) -> None:
        earlier = vertical_observation(seconds=0, hip_y=10)
        nearest = vertical_observation(seconds=1, hip_y=80)
        current = vertical_observation(seconds=2, hip_y=210)
        self.assertEqual(
            "hip_downward_speed=1.25body_axis_lengths/s >= 1.00body_axis_lengths/s",
            HipDownwardSpeedFallRule(1, 2, 0.2, 2).evaluate(context(current, (earlier, nearest, current))),
        )

    def test_vertical_speed_rejects_large_current_reference_scale_change(self) -> None:
        history = (
            vertical_observation(seconds=0, hip_y=10, torso_length=80),
            vertical_observation(seconds=0.5, hip_y=10, torso_length=100),
            vertical_observation(seconds=1, hip_y=240, torso_length=240),
            vertical_observation(seconds=1.5, hip_y=330, torso_length=80),
        )

        self.assertIsNone(
            HipDownwardSpeedFallRule(0.5, 0.5, 0.1, 2).evaluate(context(history[-1], history))
        )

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

    def test_timeline_rewind_clears_agent_tracks_and_cooldown(self) -> None:
        analyzer = self._fall_analyzer(cooldown_seconds=30)
        agent_id = "agent"
        analyzer._tracks[agent_id][1] = _Track((0, 0, 1, 1), 0, deque())
        analyzer._last_fall_at[(agent_id, 1)] = BASE_TIME
        analyzer._last_rule_time_by_agent[agent_id] = BASE_TIME + timedelta(seconds=20)

        analyzer._reset_rewound_agent_timeline(agent_id, BASE_TIME + timedelta(seconds=15))

        self.assertEqual({}, analyzer._tracks[agent_id])
        self.assertNotIn((agent_id, 1), analyzer._last_fall_at)

    @staticmethod
    def _fall_analyzer(cooldown_seconds: float) -> ServerFrameAnalyzer:
        """Создать минимальный analyzer для проверки state-only cooldown логики."""
        analyzer = object.__new__(ServerFrameAnalyzer)
        analyzer.config = SimpleNamespace(fall_cooldown_seconds=cooldown_seconds)
        analyzer.rules = SimpleNamespace(
            minimum_candidate_votes=1, minimum_confirmation_votes=1,
        )
        analyzer._tracks = defaultdict(dict)
        analyzer._last_fall_at = {}
        analyzer._last_rule_time_by_agent = {}
        analyzer._candidate_matches = lambda current, history: ["position"]
        analyzer._confirmation_matches = lambda current, history: ["motion"]
        for track_id in (1, 2):
            analyzer._tracks["agent"][track_id] = _Track(
                (0, 0, 100, 100), 0, deque(),
            )
        return analyzer
