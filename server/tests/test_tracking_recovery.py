from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from terentiy_server.application.service_interfaces import MlWorkItem
from terentiy_server.ml.analyzer import ServerFrameAnalyzer
from terentiy_server.ml.providers import PersonCandidate, PoseCandidate, ProviderKeypoint
from terentiy_server.ml.rule_interfaces import Keypoint
from terentiy_server.ml.tracking import TrackingRecovery


NOW = datetime(2026, 10, 26, tzinfo=timezone.utc)


def torso(x, y):
    return (Keypoint("left_shoulder", x - 15, y, 0.9),
            Keypoint("right_shoulder", x + 15, y, 0.9),
            Keypoint("left_hip", x - 10, y + 60, 0.9),
            Keypoint("right_hip", x + 10, y + 60, 0.9))


def analyzer():
    result = object.__new__(ServerFrameAnalyzer)
    result.config = SimpleNamespace(
        tracking_iou_threshold=0.2, tracking_history_seconds=15,
        tracking_max_consecutive_pose_misses=4,
        pose=SimpleNamespace(keypoint_confidence_threshold=0.5),
    )
    result._tracks = defaultdict(dict)
    result._next_track_id = 1
    result._last_rule_time_by_agent = {}
    result._last_fall_at = {}
    result._pending_candidates = {}
    result._candidate_baselines = {}
    result._confirmation_started_at = {}
    result._confirmation_last_observed_at = {}
    return result


def frame(subject, seconds, poses, people=None):
    item = SimpleNamespace(agent_id="agent", captured_at=NOW + timedelta(seconds=seconds),
                           source_video_started_at_seconds=None, source_video_offset_seconds=None)
    return subject._build_observations(item, poses, people)


class TrackingRecoveryTests(unittest.TestCase):
    def test_extraction_preserves_detector_order_and_assigns_tracks_without_pose(self):
        subject = analyzer()
        subject.config.pose.top_down_crop_margin_ratio = 0.0
        subject.rules = SimpleNamespace(keypoint_span_initial_pixels=8, keypoint_span_tracked_pixels=4)
        first_person = PersonCandidate((0, 0, 100, 200), 0.9)
        second_person = PersonCandidate((100, 0, 200, 200), 0.8)
        subject._person_model = Mock()
        subject._person_model.detect.side_effect = [[first_person], [first_person, second_person]]
        points = tuple(ProviderKeypoint(p.name, p.x, p.y, p.confidence) for p in torso(50, 30))
        pose = PoseCandidate(None, 0.87654, points)
        subject._pose_model = Mock()
        subject._pose_model.detect.side_effect = [[pose], [], [], [], [pose], []]
        subject._detect_fall = Mock(side_effect=AssertionError("Extraction must not evaluate fall rules"))
        image = np.zeros((200, 200, 3), dtype=np.uint8)

        first = subject.extract_frame(MlWorkItem("job-1", "frame-1", "agent", "camera", NOW, "", "", 1), image)
        later = NOW + timedelta(seconds=0.3)
        second = subject.extract_frame(MlWorkItem("job-2", "frame-2", "agent", "camera", later, "", "", 1), image)

        self.assertEqual(later, second.timestamp)
        self.assertEqual([first_person, second_person], [row.detection for row in second.people])
        retained, created = second.people
        self.assertEqual(first.people[0].track.track_id, retained.track.track_id)
        self.assertEqual("iou", retained.track.method)
        self.assertAlmostEqual(0.3, retained.track.seconds_since_previous_pose)
        self.assertEqual((), retained.keypoints)
        self.assertIsNone(retained.pose_confidence)
        self.assertEqual(0.87654, created.pose_confidence)
        self.assertEqual(0, created.pose_crop_rotation_deg)
        self.assertEqual(150 - 15, created.keypoints[0].x)
        self.assertEqual([created.track.track_id], [pose.track_id for pose in second.tracked_poses])

    def test_saved_fall_transitions_recover_same_person_among_other_detections(self):
        cases = json.loads((Path(__file__).parent / "fixtures/tracking-fall-transitions.json").read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(video=case["video"]):
                subject = analyzer()
                subject.config.pose.keypoint_confidence_threshold = 0.15
                results = []
                for sample in case["frames"]:
                    poses = [(tuple(p["bbox_xyxy"]), tuple(Keypoint(**k) for k in p["keypoints"])) for p in sample["poses"]]
                    people = [PersonCandidate(tuple(p["bbox_xyxy"]), p["confidence"]) for p in sample["people"]]
                    results.append(frame(subject, sample["seconds"], poses, people))
                old_id = results[0][case["old_pose_index"]].track_id
                new_id = results[1][case["new_pose_index"]].track_id
                self.assertEqual(old_id, new_id)
                self.assertTrue(any(d["track_id"] == old_id and d["method"] == "pose_recovery"
                                    for d in subject._tracking_diagnostics))

    def test_recovery_limits_reject_invalid_or_nonfinite_values(self):
        for name, value in (("max_gap_seconds", 0), ("max_center_distance", float("nan")),
                            ("ambiguity_margin", float("inf")), ("max_scale_ratio", 0.5)):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    TrackingRecovery(**{name: value})

    def test_fall_5_box_jump_preserves_identity_history_and_candidate_state(self):
        subject = analyzer()
        # Detector boxes from frames 22 and 23 of the reported fall_5 clip.
        old = (636.79, 98.09, 783.06, 386.18)
        new = (670.60, 287.82, 825.44, 479.26)
        first = frame(subject, 0, [(old, torso(710, 220))])[0]
        key = ("agent", first.track_id)
        subject._pending_candidates[key] = NOW + timedelta(seconds=3)
        subject._candidate_baselines[key] = first
        subject._confirmation_started_at[key] = NOW
        current = frame(subject, 0.32, [(new, torso(750, 320))])[0]

        self.assertEqual(first.track_id, current.track_id)
        self.assertEqual([first, current], list(subject._tracks["agent"][first.track_id].observations))
        self.assertIs(first, subject._candidate_baselines[key])
        self.assertEqual(NOW + timedelta(seconds=3), subject._pending_candidates[key])
        self.assertEqual(NOW, subject._confirmation_started_at[key])
        self.assertEqual("pose_recovery", subject._tracking_diagnostics[0]["method"])

    def test_short_pose_gap_recovers_but_does_not_invent_observations(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30))])[0]
        self.assertEqual([], frame(subject, 0.3, [], [PersonCandidate((5, 0, 105, 200), 0.9)]))
        self.assertEqual(1, len(subject._tracks["agent"][first.track_id].observations))
        self.assertTrue(subject._tracking_diagnostics[0]["pose_missing"])
        current = frame(subject, 0.6, [((0, 150, 200, 250), torso(100, 160))])[0]
        self.assertEqual(first.track_id, current.track_id)

    def test_stale_track_is_not_recovered(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30))])[0]
        current = frame(subject, 1.1, [((0, 150, 200, 250), torso(100, 160))])[0]
        self.assertNotEqual(first.track_id, current.track_id)

    def test_distant_person_does_not_inherit_track(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30))])[0]
        current = frame(subject, 0.3, [((700, 150, 900, 250), torso(800, 160))])[0]
        self.assertNotEqual(first.track_id, current.track_id)

    def test_two_nearby_tracks_make_recovery_ambiguous(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30)),
                                   ((10, 0, 110, 200), torso(60, 30))])
        current = frame(subject, 0.3, [((0, 150, 200, 250), torso(100, 160))])[0]
        self.assertNotIn(current.track_id, [p.track_id for p in first])

    def test_two_similar_detections_do_not_split_and_reuse_old_identity(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30))])[0]
        current = frame(subject, 0.3, [((0, 150, 200, 250), torso(100, 160)),
                                      ((10, 150, 210, 250), torso(110, 160))])
        self.assertNotIn(first.track_id, [p.track_id for p in current])
        self.assertEqual(2, len({p.track_id for p in current}))

    def test_two_separated_people_keep_ids_when_detection_order_changes(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30)),
                                   ((500, 0, 600, 200), torso(550, 30))])
        current = frame(subject, 0.3, [((500, 150, 700, 250), torso(600, 160)),
                                      ((0, 150, 200, 250), torso(100, 160))])
        self.assertEqual([first[1].track_id, first[0].track_id], [p.track_id for p in current])

    def test_duplicate_near_assigned_person_cannot_steal_other_track(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30)),
                                   ((0, -150, 100, 50), torso(50, -100))])
        current = frame(subject, 0.3, [((0, 0, 100, 200), torso(50, 30)),
                                      ((0, 150, 200, 250), torso(100, 160))])
        self.assertEqual(first[0].track_id, current[0].track_id)
        self.assertNotEqual(first[1].track_id, current[1].track_id)

    def test_person_without_pose_is_assigned_to_only_one_track(self):
        subject = analyzer()
        first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30)),
                                   ((10, 0, 110, 200), torso(60, 30))])
        frame(subject, 0.3, [], [PersonCandidate((0, 0, 100, 200), 0.9)])
        self.assertEqual([0, 1], [subject._tracks["agent"][p.track_id].missed for p in first])

    def test_large_scale_jump_and_sparse_distant_pose_are_rejected(self):
        for bbox, points in [((-500, -500, 600, 600), torso(50, 30)),
                              ((0, 150, 200, 250), (Keypoint("left_elbow", 50, 160, 0.9),))]:
            with self.subTest(bbox=bbox):
                subject = analyzer()
                first = frame(subject, 0, [((0, 0, 100, 200), torso(50, 30))])[0]
                current = frame(subject, 0.3, [(bbox, points)])[0]
                self.assertNotEqual(first.track_id, current.track_id)


if __name__ == "__main__":
    unittest.main()
