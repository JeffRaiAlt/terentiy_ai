from datetime import datetime, timedelta, timezone

from terentiy_server.ml.fall_rules.depthwise import DepthwiseFallRule
from terentiy_server.ml.rule_interfaces import Keypoint, PoseObservation, RuleContext


def test_depthwise_fall_requires_sustained_projection_on_the_same_track():
    start = datetime(2026, 11, 25, tzinfo=timezone.utc)

    def pose(seconds, shoulder_y, hip_y, width, height, track_id=1):
        points = (
            Keypoint("left_shoulder", 40, shoulder_y, 0.9),
            Keypoint("right_shoulder", 60, shoulder_y, 0.9),
            Keypoint("left_hip", 40, hip_y, 0.9),
            Keypoint("right_hip", 60, hip_y, 0.9),
        )
        return PoseObservation(start + timedelta(seconds=seconds), track_id, (0, 0, width, height), points)

    rule = DepthwiseFallRule(minimum_duration=0.6)
    upright = pose(0, 20, 120, 70, 200)
    approach = pose(0.25, 20, 120, 70, 200)
    onset = pose(0.5, 60, 110, 84, 150)
    held = pose(0.8, 65, 110, 90, 150)
    confirmed = pose(1.1, 65, 110, 90, 150)
    straightened = pose(0.8, 20, 120, 70, 200)
    other_track = pose(1.1, 65, 110, 90, 150, track_id=2)

    baseline = (upright, approach)
    assert rule.evaluate(RuleContext(confirmed, (*baseline, onset, held), 0.15)).passed
    assert not rule.evaluate(RuleContext(held, (*baseline, onset), 0.15)).passed
    assert not rule.evaluate(RuleContext(confirmed, (*baseline, onset), 0.15)).passed
    assert not rule.evaluate(RuleContext(confirmed, (*baseline, onset, straightened), 0.15)).passed
    assert not rule.evaluate(RuleContext(other_track, (*baseline, onset, held), 0.15)).passed

    # The box widens before the torso shortens, then narrows in the final pose.
    widening = pose(0.5, 60, 137, 94, 150)
    short_onset = pose(0.8, 60, 105, 60, 125)
    short_held = pose(1.1, 60, 105, 60, 125)
    short_confirmed = pose(1.4, 60, 105, 60, 125)
    result = rule.evaluate(RuleContext(short_confirmed, (*baseline, widening, short_onset, short_held), 0.15))
    assert result.passed and result.parameters["evidence"] == "foreshortened_torso"

    # A lateral fall can retain a long projected torso even after the box flattens.
    wide_onset = pose(0.5, 60, 145, 145, 110)
    wide_held = pose(0.8, 60, 145, 145, 110)
    wide_confirmed = pose(1.1, 60, 145, 145, 110)
    result = rule.evaluate(RuleContext(wide_confirmed, (*baseline, wide_onset, wide_held), 0.15))
    assert result.passed and result.parameters["evidence"] == "wide_pose"
