from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest

from terentiy_server.ml.analyzer import ServerFrameAnalyzer, _Track
from terentiy_server.ml.fall_rules import AngularVelocityFallRule, HipDownwardSpeedFallRule
from terentiy_server.ml.pose_rules import AspectRatioPositionRule, BodyOrientationPositionRule
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation, PoseRule, RuleContext


BASE_TIME = datetime(2026, 9, 24, tzinfo=timezone.utc)


def observation(*, seconds: int, bbox: tuple[float, float, float, float] = (0, 0, 100, 100), shoulder: tuple[float, float] = (50, 10), hip: tuple[float, float] = (50, 90)) -> PoseObservation:
    return PoseObservation(
        BASE_TIME + timedelta(seconds=seconds), 1, bbox,
        (Keypoint("left_shoulder", *shoulder, 0.9), Keypoint("right_shoulder", *shoulder, 0.9), Keypoint("left_hip", *hip, 0.9), Keypoint("right_hip", *hip, 0.9)),
    )


def context(current: PoseObservation, history: tuple[PoseObservation, ...]) -> RuleContext:
    return RuleContext(current, history, 0.5)


class PoseRuleTests(unittest.TestCase):
    def test_all_rules_share_the_pose_rule_contract(self) -> None:
        rules = (AspectRatioPositionRule(1.2), BodyOrientationPositionRule(2, 55, 25, 8), HipDownwardSpeedFallRule(100, 0.5, 0.15), AngularVelocityFallRule(55, 60))
        self.assertTrue(all(isinstance(rule, PoseRule) for rule in rules))

    def test_position_rules_report_horizontal_pose_and_orientation_change(self) -> None:
        upright = observation(seconds=0)
        lying = observation(seconds=1, bbox=(0, 0, 140, 100), shoulder=(10, 50), hip=(90, 50))
        self.assertEqual("aspect_ratio=1.400", AspectRatioPositionRule(1.2).evaluate(context(lying, (upright, lying))))
        self.assertEqual("body_angle=90.0", BodyOrientationPositionRule(2, 55, 25, 8).evaluate(context(lying, (upright, lying))))

    def test_fall_rules_report_downward_and_angular_motion(self) -> None:
        upright = observation(seconds=0, shoulder=(50, 10), hip=(50, 50))
        falling = observation(seconds=1, shoulder=(10, 100), hip=(110, 100))
        rule_context = context(falling, (upright, falling))
        self.assertEqual("hip_downward_speed=50.0px/s >= 40.0px/s", HipDownwardSpeedFallRule(40, 1, 0.1).evaluate(rule_context))
        self.assertEqual("angular_speed=90.0deg/s", AngularVelocityFallRule(55, 60).evaluate(rule_context))

    def test_low_confidence_keypoints_do_not_vote(self) -> None:
        previous = observation(seconds=0)
        current = PoseObservation(BASE_TIME + timedelta(seconds=1), 1, (0, 0, 140, 100), (Keypoint("left_shoulder", 10, 50, 0.1), Keypoint("left_hip", 90, 50, 0.1)))
        self.assertIsNone(BodyOrientationPositionRule(2, 55, 25, 8).evaluate(context(current, (previous, current))))

    def test_vertical_speed_requires_both_confident_hips(self) -> None:
        previous = observation(seconds=0, hip=(50, 10))
        current = PoseObservation(
            BASE_TIME + timedelta(seconds=1), 1, (0, 0, 100, 100),
            (Keypoint("left_hip", 50, 100, 0.9),),
        )
        self.assertIsNone(HipDownwardSpeedFallRule(40, 1, 0.1).evaluate(context(current, (previous, current))))

    def test_vertical_speed_uses_configured_history_interval_not_nearest_sample(self) -> None:
        earlier = observation(seconds=0, hip=(50, 10))
        nearest = observation(seconds=1, hip=(50, 80))
        current = observation(seconds=2, hip=(50, 210))
        self.assertEqual(
            "hip_downward_speed=100.0px/s >= 90.0px/s",
            HipDownwardSpeedFallRule(90, 2, 0.2).evaluate(context(current, (earlier, nearest, current))),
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
