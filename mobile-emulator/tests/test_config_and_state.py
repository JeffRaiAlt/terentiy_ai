from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from terentiy_mobile_emulator.config import MobileEmulatorSettings
from terentiy_mobile_emulator.state import MobileSession, MobileSessionStore


class MobileConfigurationTests(unittest.TestCase):
    def test_example_configuration_is_self_contained(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with patch.dict(
            os.environ,
            {
                "TERENTIY_MOBILE_DEVICE_ID": "phone-test-01",
                "TERENTIY_MOBILE_INSTALLATION_CODE": "INSTALL-TEST",
            },
            clear=False,
        ):
            settings = MobileEmulatorSettings.from_file(project / "config" / "mobile.example.toml")
        self.assertEqual("http://127.0.0.1:8080", settings.server.base_url)
        self.assertEqual("phone-test-01", settings.mobile.device_id)
        self.assertEqual("INSTALL-TEST", settings.mobile.installation_code)
        self.assertEqual(project / "var" / "state" / "mobile-session.json", settings.state.session_path)
        self.assertFalse(hasattr(settings, "agent"))

    def test_requires_an_http_server_url(self) -> None:
        content = """
[logging]
console = true
[server]
base_url = "not-a-url"
[mobile]
device_id = "phone"
[state]
session_path = "session.json"
[downloads]
directory = "downloads"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mobile.toml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "http"):
                MobileEmulatorSettings.from_file(path)


class MobileSessionStoreTests(unittest.TestCase):
    def test_session_round_trip_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state" / "session.json"
            store = MobileSessionStore(path)
            self.assertIsNone(store.load())
            store.save(MobileSession("opaque-token", "household-1"))
            self.assertEqual(MobileSession("opaque-token", "household-1"), store.load())
            self.assertNotIn("123456", path.read_text(encoding="utf-8"))
            store.clear()
            self.assertIsNone(store.load())
