from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from terentiy_agent.config import AgentSettings


class AgentSettingsTests(unittest.TestCase):
    def test_loads_agent_local_environment_without_overriding_process_environment(self) -> None:
        content = """
[logging]
console = true
[server]
base_url = "http://example.test"
[agent]
name = "agent"
camera_id = "camera"
software_version = "test"
installation_code = "${TERENTIY_INSTALLATION_CODE}"
[state]
identity_path = "identity.json"
pending_commands_path = "commands.json"
[health]
[camera]
source = "virtual"
rtsp_url = ""
[virtual_camera]
directory = "video"
[frames]
spool_directory = "spool"
[video_buffer]
directory = "buffer"
clips_directory = "clips"
[commands]
"""
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "agent"
            config_directory = project / "config"
            config_directory.mkdir(parents=True)
            (project / ".env.local").write_text(
                "TERENTIY_INSTALLATION_CODE=from-local-file\n", encoding="utf-8"
            )
            path = config_directory / "agent.toml"
            path.write_text(content, encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    "from-local-file", AgentSettings.from_file(path).agent.installation_code
                )
            with patch.dict(
                os.environ, {"TERENTIY_INSTALLATION_CODE": "from-process"}, clear=True
            ):
                self.assertEqual(
                    "from-process", AgentSettings.from_file(path).agent.installation_code
                )

    def test_example_configuration_is_self_contained_and_has_no_ml_section(self) -> None:
        project = Path(__file__).resolve().parents[1]
        config_path = project / "config" / "agent.example.toml"
        with patch.dict(
            os.environ,
            {
                "TERENTIY_INSTALLATION_CODE": "test-installation-code",
                "TERENTIY_RTSP_URL": "rtsp://example.test/stream",
            },
            clear=False,
        ):
            settings = AgentSettings.from_file(config_path)
        self.assertEqual("http://127.0.0.1:8080", settings.server.base_url)
        self.assertEqual("room-edge-01", settings.agent.name)
        self.assertEqual(project / "var" / "state" / "identity.json", settings.state.identity_path)
        self.assertFalse(hasattr(settings, "ml"))

    def test_requires_a_camera_secret(self) -> None:
        content = """
[logging]
console = true
[server]
base_url = "http://example.test"
[agent]
name = "agent"
camera_id = "camera"
software_version = "test"
installation_code = "code"
[state]
identity_path = "identity.json"
pending_commands_path = "commands.json"
[health]
[camera]
rtsp_url = "${MISSING_RTSP_SECRET}"
[frames]
spool_directory = "spool"
[video_buffer]
directory = "buffer"
clips_directory = "clips"
[commands]
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.toml"
            path.write_text(content, encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "MISSING_RTSP_SECRET"):
                    AgentSettings.from_file(path)

    def test_virtual_camera_does_not_require_an_rtsp_url(self) -> None:
        project = Path(__file__).resolve().parents[1]
        source = (project / "config" / "agent.example.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.toml"
            path.write_text(source.replace('source = "rtsp"', 'source = "virtual"'), encoding="utf-8")
            with patch.dict(os.environ, {"TERENTIY_INSTALLATION_CODE": "code"}, clear=True):
                settings = AgentSettings.from_file(path)
        self.assertEqual("virtual", settings.camera.source)
        self.assertEqual("video-fragments", settings.virtual_camera.directory.name)
        self.assertIsNone(settings.virtual_camera.archive_directory)
        self.assertEqual(1, settings.virtual_camera.watch_interval_seconds)
