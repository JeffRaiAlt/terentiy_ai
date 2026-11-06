from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from terentiy_server.ml.analyzer import ServerFrameAnalyzer
from terentiy_server.ml.providers import PersonCandidate, PoseCandidate, ProviderKeypoint


def skeleton(*, legs=True, confidence=0.8):
    points = [ProviderKeypoint("left_shoulder", 20, 10, confidence),
              ProviderKeypoint("right_shoulder", 40, 10, confidence),
              ProviderKeypoint("left_hip", 20, 60, confidence),
              ProviderKeypoint("right_hip", 40, 60, confidence)]
    if legs:
        points += [ProviderKeypoint("left_knee", 20, 75, confidence),
                   ProviderKeypoint("right_knee", 40, 75, confidence),
                   ProviderKeypoint("left_ankle", 20, 90, confidence),
                   ProviderKeypoint("right_ankle", 40, 90, confidence)]
    return PoseCandidate(None, confidence, tuple(points))


class PoseSelectionTests(unittest.TestCase):
    def detect(self, responses):
        subject = object.__new__(ServerFrameAnalyzer)
        subject.config = SimpleNamespace(pose=SimpleNamespace(
            top_down_crop_margin_ratio=0, keypoint_confidence_threshold=0.25), tracking_iou_threshold=0.2)
        subject.rules = SimpleNamespace(keypoint_span_initial_pixels=8, keypoint_span_tracked_pixels=4,
                                        body_axis_minimum_length_ratio=0.15)
        subject._pose_model = Mock()
        subject._pose_model.detect.side_effect = responses
        poses, diagnostics = subject._detect_poses(np.zeros((120, 120, 3), dtype=np.uint8),
                                                  [PersonCandidate((10, 10, 110, 110), 0.9)])
        return subject, poses, diagnostics

    def test_elbow_only_toy_pose_is_rejected_and_rotated_attempt_is_tried(self):
        toy = PoseCandidate(None, 0.99, (ProviderKeypoint("left_shoulder", 20, 10, 0.9),
                                        ProviderKeypoint("left_elbow", 20, 70, 0.9)))
        subject, poses, diagnostics = self.detect([[toy], []])
        self.assertEqual(2, subject._pose_model.detect.call_count)
        self.assertEqual([], poses)
        self.assertEqual(1, diagnostics["rejected_by_rule"]["insufficient_torso_support"])
        self.assertIsNone(diagnostics["attempts"][0]["selected"])

    def test_nonempty_but_filtered_response_does_not_block_retry(self):
        subject, poses, diagnostics = self.detect([[skeleton(confidence=0.1)], [skeleton()]])
        self.assertEqual(2, subject._pose_model.detect.call_count)
        self.assertEqual(1, len(poses))
        self.assertEqual("rotated_90", diagnostics["attempts"][0]["selected"])
        self.assertEqual((20, 89), (poses[0][1][0].x, poses[0][1][0].y))

    def test_missing_legs_trigger_retry_and_more_complete_skeleton_wins(self):
        subject, poses, diagnostics = self.detect([[skeleton(legs=False, confidence=0.99)], [skeleton()]])
        self.assertEqual(2, subject._pose_model.detect.call_count)
        self.assertEqual(8, len(poses[0][1]))
        self.assertEqual("rotated_90", diagnostics["attempts"][0]["selected"])

    def test_good_original_does_not_trigger_extra_inference(self):
        subject, poses, diagnostics = self.detect([[skeleton()]])
        self.assertEqual(1, subject._pose_model.detect.call_count)
        self.assertEqual(1, len(poses))
        self.assertEqual("original", diagnostics["attempts"][0]["selected"])

    def test_failed_retry_keeps_usable_original_with_missing_legs(self):
        subject, poses, diagnostics = self.detect([[skeleton(legs=False)], []])
        self.assertEqual(2, subject._pose_model.detect.call_count)
        self.assertEqual(4, len(poses[0][1]))
        self.assertEqual("original", diagnostics["attempts"][0]["selected"])

    def test_candidate_is_selected_by_anatomical_support_before_model_score(self):
        _, poses, _ = self.detect([[skeleton(legs=False, confidence=0.99), skeleton(confidence=0.8)]])
        self.assertEqual(8, len(poses[0][1]))

    def test_nonfinite_keypoints_do_not_reach_geometry(self):
        candidate = skeleton()
        invalid = PoseCandidate(None, 0.9, candidate.keypoints + (ProviderKeypoint("nose", float("nan"), 0, 0.9),))
        _, poses, diagnostics = self.detect([[invalid], []])
        self.assertEqual([], poses)
        self.assertEqual(1, diagnostics["rejected_by_rule"]["invalid_keypoints"])

    def test_short_axis_does_not_discard_hips_needed_for_tracking_and_speed(self):
        short = PoseCandidate(None, 0.8, (
            ProviderKeypoint("left_shoulder", 20, 40, 0.8),
            ProviderKeypoint("right_shoulder", 50, 40, 0.8),
            ProviderKeypoint("left_hip", 20, 50, 0.8),
            ProviderKeypoint("right_hip", 50, 50, 0.8)))
        subject, poses, diagnostics = self.detect([[short], []])
        self.assertEqual(2, subject._pose_model.detect.call_count)
        self.assertEqual(4, len(poses[0][1]))
        self.assertIn("unreliable_body_axis", diagnostics["attempts"][0]["attempts"][0]["retry_reasons"])


if __name__ == "__main__":
    unittest.main()
