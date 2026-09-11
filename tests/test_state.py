from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from terentiy.common.config import AgentConfig, LoggingConfig, load_toml
from terentiy.edge.state import AgentIdentity, AgentStateStore


class ConfigurationTest(unittest.TestCase):
    def test_logging_level_is_optional_and_case_insensitive(self) -> None:
        """Проверить default INFO и нормализацию явно заданного уровня."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text("[server]\n", encoding="utf-8")
            self.assertEqual("INFO", LoggingConfig.from_file(path).level)

            path.write_text('[logging]\nlevel = "debug"\n', encoding="utf-8")
            self.assertEqual("DEBUG", LoggingConfig.from_file(path).level)

    def test_environment_expansion_and_empty_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.toml"
            path.write_text('secret = "${TEST_TERENTIY_SECRET}"\noptional = "${MISSING_TERENTIY_VALUE:-}"\n', encoding="utf-8")
            os.environ["TEST_TERENTIY_SECRET"] = "value"
            try:
                data = load_toml(path)
            finally:
                os.environ.pop("TEST_TERENTIY_SECRET", None)
            self.assertEqual("value", data["secret"])
            self.assertEqual("", data["optional"])

    def test_agent_does_not_require_server_secret(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text('''
[server]
initial_password = "${UNSET_SERVER_SECRET}"
[agent]
server_url = "http://localhost:8080"
state_path = "state.json"
agent_name = "agent"
camera_id = "camera"
software_version = "0.1.0"
installation_code = "test-code"
heartbeat_interval_seconds = 1
registration_poll_seconds = 1
[agent.camera]
rtsp_url = "rtsp://camera/stream"
[agent.pose]
# Pose-секция обязательна в новой edge-конфигурации и не использует server secret.
weights = "pose.pt"
provider = "ultralytics"
confidence_threshold = 0.25
keypoint_confidence_threshold = 0.25
iou_threshold = 0.45
image_size = 640
device = "cpu"
sample_interval_seconds = 0.5
diagnostic_enabled = false
diagnostic_image_directory = "pose-diagnostics"
diagnostic_max_images = 2
min_keypoint_span_pixels = 80
mediapipe_num_poses = 1
mediapipe_min_pose_detection_confidence = 0.5
mediapipe_min_pose_presence_confidence = 0.5
mediapipe_min_tracking_confidence = 0.5
mmpose_pose2d = "human"
mmpose_pose2d_weights = ""
mmpose_detector = ""
mmpose_detector_weights = ""
''', encoding="utf-8")
            self.assertEqual("agent", AgentConfig.from_file(path).agent_name)


class StateStoreTest(unittest.TestCase):
    def test_identity_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = AgentStateStore(Path(directory) / "state.json")
            identity = AgentIdentity(agent_id="agent", device_token="token")
            store.save(identity)
            self.assertEqual(identity, store.load())


if __name__ == "__main__":
    unittest.main()
