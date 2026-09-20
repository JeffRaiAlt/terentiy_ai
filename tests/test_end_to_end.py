from __future__ import annotations

import base64
import socket
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
import uvicorn
from pathlib import Path

from terentiy.common.config import AgentConfig, CameraConfig
from terentiy.common.http_client import ApiError
from terentiy.edge.agent import EdgeAgent, ImagePipeline
from terentiy.edge.backend import BackendClient
from terentiy.edge.frame_source import FrameReadResult, FrameSource
from terentiy.edge.media import (
    JpegEncoder,
    MlDiagnosticImageWriter,
    MotionDiagnosticImageWriter,
    MotionJpegEncoder,
)
from terentiy.edge.ml import (
    DisabledMlAdapter, FrameInput, MlAdapter, PersonDetection, PersonDetectionResult,
)
from terentiy.edge.state import AgentIdentity, AgentStateStore
from terentiy.edge.motion import MotionDetectionResult
from terentiy.mobile.client import MobileClient
from terentiy.database.database import SQLiteDatabase
from terentiy.database.provision import provision_database
from terentiy.server.http import create_http_app
from terentiy.server.dao.sqlite.server_daos import SQLiteServerDaos
from terentiy.server.installation_codes import Installation, InstallationCodeRegistry
from terentiy.server.service import TerentiyService


class FakeCamera(FrameSource):
    """Test-only camera double; production supports RTSP only."""

    def __init__(self) -> None:
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def read(self) -> FrameReadResult:
        return (
            FrameReadResult.available(object(), discontinuity=True)
            if self.connected else FrameReadResult.temporary_unavailable()
        )

    def close(self) -> None:
        self.connected = False


class ReadyMlAdapter(MlAdapter):
    """Успешный ML test double для проверки передачи обработанного кадра."""

    @property
    def ready(self) -> bool:
        """Тестовая модель считается запущенной."""
        return True

    @property
    def model_name(self) -> str:
        """Вернуть имя тестовой модели."""
        return "test-model"

    @property
    def model_version(self) -> str:
        """Вернуть версию тестовой модели."""
        return "1.0"

    def detect(self, frame: FrameInput) -> PersonDetectionResult:
        """Вернуть одну стабильную детекцию без настоящего инференса."""
        del frame
        return PersonDetectionResult(
            success=True, person_present=True,
            detections=[PersonDetection((1, 2, 3, 4), 0.9)],
            model_name="test-model", model_version="1.0",
        )


class FakeJpegEncoder(JpegEncoder):
    """Кодировщик test double без зависимости от OpenCV и ndarray."""

    def encode(self, frame: object, result: PersonDetectionResult) -> bytes:
        """Вернуть минимальные проверяемые JPEG-байты."""
        del frame, result
        return b"\xff\xd8processed-frame\xff\xd9"


class FakeMotionJpegEncoder(MotionJpegEncoder):
    """Motion-кодировщик test double без зависимости от ndarray."""

    def encode(self, frame: object, result: MotionDetectionResult) -> bytes:
        """Вернуть отличимые от YOLO проверяемые JPEG-байты."""
        del frame, result
        return b"\xff\xd8motion-frame\xff\xd9"


class EndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary.name) / "server.db"
        provision_database(database_path)
        self.database = SQLiteDatabase(database_path)
        self.daos = SQLiteServerDaos(self.database)
        self.service = TerentiyService(
            self.daos, InstallationCodeRegistry({"INSTALL-TEST": Installation("house-test", "Test house")}),
            offline_after=30,
        )
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        self.port = probe.getsockname()[1]
        probe.close()
        self.server = uvicorn.Server(uvicorn.Config(create_http_app(self.service), host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"
        time.sleep(0.1)

    def tearDown(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=2)
        self.database.close()
        self.temporary.cleanup()

    def test_installation_activates_two_mobiles_and_agent(self) -> None:
        edge = BackendClient(self.base_url)
        mobile = MobileClient(self.base_url, "phone-one")
        second_mobile = MobileClient(self.base_url, "phone-two")

        mobile.activate("INSTALL-TEST", "123456")
        second_mobile.activate("INSTALL-TEST", "654321")
        claimed = edge.activate("test-laptop", "camera-1", "0.1.0", "INSTALL-TEST")

        state_store = AgentStateStore(Path(self.temporary.name) / "agent-state.json")
        state_store.save(AgentIdentity(agent_id=claimed["agent_id"], device_token=claimed["device_token"]))
        agent = EdgeAgent(
            AgentConfig(
                server_url=self.base_url, state_path=state_store.path,
                agent_name="test-laptop", camera_id="camera-1", software_version="0.1.0",
                installation_code="INSTALL-TEST",
                heartbeat_interval_seconds=0.01, image_publish_interval_seconds=5,
                registration_poll_seconds=0.01,
                camera=CameraConfig(rtsp_url="rtsp://camera/stream"),
            ),
            edge, FakeCamera(), state_store, ImagePipeline(DisabledMlAdapter(), FakeJpegEncoder()),
        )
        agent.connect_source()
        agent.read_frame()
        agent.heartbeat()
        agents = mobile.agents()
        self.assertEqual(1, len(agents))
        self.assertTrue(agents[0]["camera_connected"])
        self.assertFalse(agents[0]["ml_ready"])
        with self.assertRaises(ApiError) as error:
            mobile.latest_image()
        self.assertEqual("image_not_available", error.exception.code)

        diagnostic_directory = Path(self.temporary.name) / "ml-diagnostics"
        ready_agent = EdgeAgent(
            agent.config, edge, FakeCamera(), state_store,
            ImagePipeline(
                ReadyMlAdapter(), FakeJpegEncoder(),
                motion_encoder=FakeMotionJpegEncoder(),
                diagnostic_writer=MlDiagnosticImageWriter(diagnostic_directory),
                motion_diagnostic_writer=MotionDiagnosticImageWriter(diagnostic_directory),
            ),
        )
        ready_agent.connect_source()
        ready_agent.read_frame()
        ready_agent.heartbeat()
        frame = object()
        captured_at = datetime.now(timezone.utc)
        motion = ready_agent.detect_motion(frame)
        detection = ready_agent.detect_people(frame, captured_at)
        self.assertIsNotNone(detection)
        person_jpeg = ready_agent.encode_person_image(frame, detection)
        motion_jpeg = ready_agent.encode_motion_image(frame, motion)
        ready_agent.save_person_diagnostic(person_jpeg, captured_at, detection)
        ready_agent.save_motion_diagnostic(motion_jpeg, captured_at, motion)
        self.assertTrue(ready_agent.publish_image(ready_agent.build_image_payload(
            captured_at, detection, motion, person_jpeg, motion_jpeg
        )))
        diagnostic_files = list(diagnostic_directory.glob("*.jpg"))
        self.assertEqual(2, len(diagnostic_files))
        self.assertTrue(any(
            "_person_count-01_conf-0.900.jpg" in path.name
            for path in diagnostic_files
        ))
        self.assertTrue(any(
            "_no-motion_regions-00_changed-0.0000.jpg" in path.name
            for path in diagnostic_files
        ))

        latest_image = mobile.latest_image()
        self.assertEqual(
            b"\xff\xd8processed-frame\xff\xd9",
            base64.b64decode(latest_image["content_base64"]),
        )
        self.assertEqual(
            b"\xff\xd8motion-frame\xff\xd9",
            base64.b64decode(latest_image["motion_content_base64"]),
        )
        self.assertFalse(latest_image["motion"]["motion_present"])
        self.assertEqual("test-model", latest_image["model_name"])

    def test_mobile_logs_in_with_its_own_pin(self) -> None:
        client = MobileClient(self.base_url, "phone-one")
        client.activate("INSTALL-TEST", "123456")
        client.login("123456")

    def test_schema_has_mobile_devices(self) -> None:
        columns = self.database.all("PRAGMA table_info(mobile_devices)")
        self.assertIn("pin_hash", {column["name"] for column in columns})



if __name__ == "__main__":
    unittest.main()
