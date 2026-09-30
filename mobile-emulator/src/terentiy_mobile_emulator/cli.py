"""Interactive and one-shot terminal interface for the mobile emulator."""

from __future__ import annotations

import json
import logging
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from terentiy_mobile_emulator.client import MobileApiClient
from terentiy_mobile_emulator.config import MobileEmulatorSettings
from terentiy_mobile_emulator.http import ApiError
from terentiy_mobile_emulator.state import MobileSession, MobileSessionStore


LOGGER = logging.getLogger(__name__)
HELP = """Available commands:
  activate [installation-code]  activate: installation code, then a new six-digit PIN
  login                         obtain a new session with the PIN
  health                        check API/PostgreSQL availability
  agents                        show edge agent health
  events [agent-id] [--full]    show confirmed events; --full includes raw ML JSON
  download <media-id> [file]    save JPEG or MP4 evidence locally
  session                       show local device/household identity
  logout                        remove only the local saved session
  help
  quit"""


def to_local_time(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return parsed.astimezone().isoformat(timespec="seconds") if parsed.tzinfo else value


def localize_response_times(value: Any) -> Any:
    if isinstance(value, list):
        return [localize_response_times(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: to_local_time(item) if key.endswith("_at") and isinstance(item, str)
        else localize_response_times(item)
        for key, item in value.items()
    }


class MobileCli:
    """A deliberately small UI surface for verifying server/mobile integration."""

    def __init__(
        self,
        settings: MobileEmulatorSettings,
        client: MobileApiClient,
        session_store: MobileSessionStore,
        *,
        output: Callable[[str], None] = print,
        pin_reader: Callable[[str], str] = input,
    ) -> None:
        self.settings = settings
        self.client = client
        self.session_store = session_store
        self.output = output
        self.pin_reader = pin_reader
        self.session = session_store.load()

    def run(self) -> None:
        self.output(f"Terentiy mobile emulator. Backend: {self.settings.server.base_url}")
        self.output(HELP)
        while True:
            try:
                words = shlex.split(input("terentiy-mobile> ").strip())
                if not words:
                    continue
                if not self.execute(words):
                    return
            except (EOFError, KeyboardInterrupt):
                self.output("\nMobile emulator stopped")
                return
            except ApiError as error:
                self._show_api_error(error)
                self.output("Request failed. Returning to the command prompt; enter the next command.")
            except (RuntimeError, ValueError, OSError) as error:
                self.output(f"Error: {error}")

    def _show_api_error(self, error: ApiError) -> None:
        """Explain transport failures without pretending there is a socket to reconnect."""
        if error.code == "network_error":
            LOGGER.warning(
                "Server unavailable | backend=%s | next_action=retry_on_next_command | error=%s",
                self.settings.server.base_url,
                error,
            )
            self.output(
                f"Server unavailable: {error}. The emulator has no persistent connection; "
                "run the command again after the server starts."
            )
            return
        LOGGER.warning("Mobile API request failed | status=%s | code=%s | error=%s", error.status, error.code, error)
        self.output(f"Server error [{error.code}, HTTP {error.status}]: {error}")

    def execute(self, words: Sequence[str], *, pin: str | None = None) -> bool:
        command, *arguments = words
        command = command.lower()
        LOGGER.info("Mobile command | command=%s | argument_count=%s", command, len(arguments))
        if command in {"quit", "exit"} and not arguments:
            return False
        if command == "help" and not arguments:
            self.output(HELP)
        elif command == "health" and not arguments:
            self._print_json(self.client.health())
        elif command == "activate" and len(arguments) <= 1:
            self._activate(arguments[0] if arguments else None, pin)
        elif command == "login" and not arguments:
            self._login(pin)
        elif command == "agents" and not arguments:
            self._print_json(self.client.agents(self._session_required()))
        elif command == "events":
            full = "--full" in arguments
            event_arguments = [item for item in arguments if item != "--full"]
            if len(event_arguments) > 1:
                self.output("Unknown command or incorrect number of arguments. Enter help.")
            else:
                events = self.client.events(
                    self._session_required(), event_arguments[0] if event_arguments else None
                )
                self._print_json(events if full else [self._event_summary(event) for event in events])
        elif command in {"download", "media"} and 1 <= len(arguments) <= 2:
            self._download(arguments[0], arguments[1] if len(arguments) == 2 else None)
        elif command == "session" and not arguments:
            self._show_session()
        elif command == "logout" and not arguments:
            self.session_store.clear()
            self.session = None
            self.output("Local mobile session removed")
        else:
            self.output("Unknown command or incorrect number of arguments. Enter help.")
        return True

    def _activate(self, command_code: str | None, pin: str | None) -> None:
        installation_code = (command_code or self.settings.mobile.installation_code).strip()
        if not installation_code:
            raise ValueError("Provide an installation code in config or as activate argument")
        source = "command argument" if command_code else "configuration"
        self.output(f"Installation code accepted from {source}; now choose a new six-digit PIN.")
        new_pin = self._valid_pin(pin, "New six-digit PIN: ")
        self.output(
            f"Sending activation request to {self.settings.server.base_url} "
            f"(timeout: {self.settings.server.request_timeout_seconds:g}s)…"
        )
        session = self.client.activate(installation_code, self.settings.mobile.device_id, new_pin)
        self._save_session(session)
        self.output("Mobile emulator activated")

    def _login(self, pin: str | None) -> None:
        supplied_pin = self._valid_pin(pin, "PIN: ")
        self.output(
            f"Sending login request to {self.settings.server.base_url} "
            f"(timeout: {self.settings.server.request_timeout_seconds:g}s)…"
        )
        session = self.client.login(self.settings.mobile.device_id, supplied_pin)
        self._save_session(session)
        self.output("Login completed")

    def _download(self, media_id: str, requested_filename: str | None) -> None:
        response = self.client.download_media(self._session_required(), media_id)
        extension = {"image/jpeg": ".jpg", "video/mp4": ".mp4"}.get(response.content_type, ".bin")
        filename = requested_filename or f"{media_id}{extension}"
        if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
            raise ValueError("Download filename must not contain a path")
        destination = self.settings.downloads.directory / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(response.content)
        LOGGER.info("Media downloaded | media_id=%s | path=%s | bytes=%s", media_id, destination, len(response.content))
        self.output(f"Media saved: {destination}")

    def _show_session(self) -> None:
        if self.session is None:
            self.output("No local mobile session")
            return
        self._print_json({
            "device_id": self.settings.mobile.device_id,
            "household_id": self.session.household_id,
            "authenticated": True,
        })

    @staticmethod
    def _event_summary(event: dict[str, Any]) -> dict[str, Any]:
        """Keep the default event view actionable; raw keypoints require --full."""
        analysis = event.get("analysis") if isinstance(event.get("analysis"), dict) else {}
        fall = analysis.get("fall") if isinstance(analysis.get("fall"), dict) else {}
        candidate_votes = fall.get("candidate_votes")
        candidate_required = fall.get("candidate_votes_required")
        confirmation_votes = fall.get("confirmation_votes")
        confirmation_required = fall.get("confirmation_votes_required")
        clip_media_id = event.get("clip_media_id")
        return {
            "id": event.get("id"),
            "captured_at": event.get("captured_at"),
            "status": event.get("status"),
            "agent_id": event.get("agent_id"),
            "frame_media_id": event.get("frame_media_id"),
            "track_id": fall.get("track_id"),
            "candidate_votes": (
                f"{candidate_votes}/{candidate_required}"
                if candidate_votes is not None and candidate_required is not None else None
            ),
            "confirmation_votes": (
                f"{confirmation_votes}/{confirmation_required}"
                if confirmation_votes is not None and confirmation_required is not None else None
            ),
            "rules": [
                *[str(item) for item in fall.get("candidate_rules", []) if isinstance(item, str)],
                *[str(item) for item in fall.get("confirmation_rules", []) if isinstance(item, str)],
            ],
            "clip_media_id": clip_media_id,
            "clip": "ready: use download <clip_media_id>",
        }

    def _session_required(self) -> MobileSession:
        if self.session is None:
            raise RuntimeError("Run activate or login first")
        return self.session

    def _save_session(self, session: MobileSession) -> None:
        self.session_store.save(session)
        self.session = session

    def _valid_pin(self, supplied: str | None, prompt: str) -> str:
        if supplied is None:
            # PyCharm's Run Console may not complete getpass input at all. The
            # emulator PIN is never persisted, so a visible standard input is
            # preferable to an apparently frozen activation flow.
            self.output("Enter a six-digit PIN now; input is visible, then press Enter.")
            pin = self.pin_reader(prompt)
        else:
            pin = supplied
        if not (pin.isdigit() and len(pin) == 6):
            raise ValueError("PIN must contain exactly six digits")
        return pin

    def _print_json(self, value: object) -> None:
        self.output(json.dumps(localize_response_times(value), ensure_ascii=False, indent=2))
