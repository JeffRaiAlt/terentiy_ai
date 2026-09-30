from __future__ import annotations

import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from terentiy_mobile_emulator.cli import MobileCli, localize_response_times
from terentiy_mobile_emulator.client import MobileApiClient
from terentiy_mobile_emulator.config import (
    DownloadConfig,
    LoggingConfig,
    MobileConfig,
    MobileEmulatorSettings,
    ServerConfig,
    StateConfig,
)
from terentiy_mobile_emulator.http import ApiError, RawResponse
from terentiy_mobile_emulator.state import MobileSession, MobileSessionStore


class _Response:
    def __init__(self, content: bytes, content_type: str = "application/json") -> None:
        self.content = content
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def read(self) -> bytes:
        return self.content

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class MobileApiClientTests(unittest.TestCase):
    def test_requests_match_the_public_mobile_api(self) -> None:
        client = MobileApiClient("http://server.test", 5)
        activation_response = _Response(
            b'{"access_token":"opaque-token","token_type":"bearer","household_id":"house-1"}'
        )
        event_response = _Response(b'{"items":[{"id":"event-1","captured_at":"2026-09-21T10:00:00Z"}]}')
        with patch("terentiy_mobile_emulator.http.urlopen", side_effect=[activation_response, event_response]) as open_url:
            session = client.activate("INSTALL-TEST", "phone-1", "123456")
            events = client.events(session, "agent-1")

        activation_request = open_url.call_args_list[0].args[0]
        self.assertEqual("http://server.test/api/v1/mobile/activate", activation_request.full_url)
        self.assertEqual(
            {"installation_code": "INSTALL-TEST", "device_id": "phone-1", "pin": "123456"},
            json.loads(activation_request.data.decode("utf-8")),
        )
        event_request = open_url.call_args_list[1].args[0]
        self.assertEqual("http://server.test/api/v1/events?agent_id=agent-1", event_request.full_url)
        self.assertEqual("Bearer opaque-token", event_request.get_header("Authorization"))
        self.assertEqual("event-1", events[0]["id"])


class _FakeClient:
    def __init__(self) -> None:
        self.activation: tuple[str, str, str] | None = None

    def activate(self, installation_code: str, device_id: str, pin: str) -> MobileSession:
        self.activation = (installation_code, device_id, pin)
        return MobileSession("token-1", "house-1")

    def login(self, _device_id: str, _pin: str) -> MobileSession:
        return MobileSession("token-2", "house-1")

    def health(self) -> dict[str, str]:
        return {"status": "ok", "database": "ok"}

    def agents(self, _session: MobileSession) -> list[dict[str, object]]:
        return [{"id": "agent-1", "online": True}]

    def events(self, _session: MobileSession, _agent_id: str | None = None) -> list[dict[str, object]]:
        return [{"id": "event-1", "captured_at": "2026-09-21T10:00:00Z"}]

    def download_media(self, _session: MobileSession, _media_id: str) -> RawResponse:
        return RawResponse(b"0000ftypisomtest", "video/mp4")


class MobileCliTests(unittest.TestCase):
    def test_activation_persists_session_and_download_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = MobileEmulatorSettings(
                LoggingConfig("INFO", True, None, 1, 0),
                ServerConfig("http://server.test", 5),
                MobileConfig("phone-1", "INSTALL-TEST"),
                StateConfig(root / "state" / "session.json"),
                DownloadConfig(root / "downloads"),
            )
            output: list[str] = []
            client = _FakeClient()
            cli = MobileCli(settings, client, MobileSessionStore(settings.state.session_path), output=output.append)
            cli.execute(["activate"], pin="123456")
            self.assertEqual(("INSTALL-TEST", "phone-1", "123456"), client.activation)
            self.assertEqual("house-1", cli.session.household_id if cli.session else None)
            self.assertTrue(any("Installation code accepted" in line for line in output))
            self.assertTrue(any("Sending activation request" in line for line in output))
            cli.execute(["download", "media-1"])
            self.assertEqual(b"0000ftypisomtest", (root / "downloads" / "media-1.mp4").read_bytes())
            with self.assertRaisesRegex(ValueError, "path"):
                cli.execute(["download", "media-1", "..\\escape.mp4"])

    def test_time_fields_are_localized_for_console_output(self) -> None:
        value = localize_response_times({"captured_at": "2026-09-21T10:00:00Z", "id": "event-1"})
        self.assertNotEqual("2026-09-21T10:00:00Z", value["captured_at"])
        self.assertEqual("event-1", value["id"])

    def test_event_summary_hides_raw_keypoints_and_exposes_clip_download_id(self) -> None:
        summary = MobileCli._event_summary({
            "id": "event-1", "agent_id": "agent-1", "captured_at": "2026-09-21T10:00:00Z",
            "status": "confirmed", "clip_media_id": "media-1",
            "analysis": {"poses": [{"keypoints": [{"name": "nose"}]}], "fall": {
                "track_id": 3, "candidate_votes": 1, "candidate_votes_required": 1,
                "confirmation_votes": 2, "confirmation_votes_required": 1,
                "candidate_rules": ["body_angle=70"],
                "confirmation_rules": ["angular_speed=100deg/s"],
            }},
        })
        self.assertEqual("media-1", summary["clip_media_id"])
        self.assertEqual("ready: use download <clip_media_id>", summary["clip"])
        self.assertEqual("1/1", summary["candidate_votes"])
        self.assertEqual("2/1", summary["confirmation_votes"])
        self.assertNotIn("analysis", summary)

    def test_interactive_network_error_is_explained_and_the_shell_keeps_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = MobileEmulatorSettings(
                LoggingConfig("INFO", True, None, 1, 0),
                ServerConfig("http://server.test", 5),
                MobileConfig("phone-1", "INSTALL-TEST"),
                StateConfig(root / "state" / "session.json"),
                DownloadConfig(root / "downloads"),
            )
            client = _FakeClient()
            client.health = lambda: (_ for _ in ()).throw(ApiError(0, "network_error", "Connection refused"))
            output: list[str] = []
            cli = MobileCli(settings, client, MobileSessionStore(settings.state.session_path), output=output.append)
            with patch("builtins.input", side_effect=["health", "quit"]):
                cli.run()

        self.assertTrue(any("Server unavailable" in line for line in output))
        self.assertTrue(any("no persistent connection" in line for line in output))

    def test_activation_network_error_returns_to_the_interactive_command_loop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = MobileEmulatorSettings(
                LoggingConfig("INFO", True, None, 1, 0),
                ServerConfig("http://server.test", 5),
                MobileConfig("phone-1", "INSTALL-TEST"),
                StateConfig(root / "state" / "session.json"),
                DownloadConfig(root / "downloads"),
            )
            client = _FakeClient()
            client.activate = lambda *_args: (_ for _ in ()).throw(ApiError(0, "network_error", "Connection refused"))
            output: list[str] = []
            cli = MobileCli(
                settings, client, MobileSessionStore(settings.state.session_path),
                output=output.append, pin_reader=lambda _prompt: "123456",
            )
            with patch("builtins.input", side_effect=["activate INSTALL-TEST", "quit"]):
                cli.run()

        self.assertTrue(any("Returning to the command prompt" in line for line in output))
