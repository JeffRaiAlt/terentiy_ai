"""Durable local agent identity and outstanding clip-command state."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _write_json_atomically(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_path.replace(path)


@dataclass(frozen=True)
class AgentIdentity:
    agent_id: str | None = None
    device_token: str | None = None

    @property
    def registered(self) -> bool:
        return bool(self.agent_id and self.device_token)


class AgentIdentityStore:
    """Persist the credential issued by the server after activation."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> AgentIdentity:
        if not self.path.exists():
            return AgentIdentity()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return AgentIdentity(
                agent_id=str(data["agent_id"]) if data.get("agent_id") else None,
                device_token=str(data["device_token"]) if data.get("device_token") else None,
            )
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RuntimeError(f"Unable to read agent identity from {self.path}") from error

    def save(self, identity: AgentIdentity) -> None:
        if not identity.registered:
            raise ValueError("Only a registered identity can be persisted")
        _write_json_atomically(self.path, asdict(identity))


@dataclass(frozen=True)
class PendingClipCommand:
    """An accepted command retained until its clip is uploaded and acknowledged."""

    command_id: str
    event_id: str
    captured_at: str
    before_seconds: float
    after_seconds: float
    clip_path: str | None = None
    # Present only for the virtual-camera demo path.  Production RTSP cameras
    # continue to construct a time slice from the rolling local buffer.
    source_video_name: str | None = None
    source_video_started_at_seconds: float | None = None
    source_video_ended_at_seconds: float | None = None
    source_video_offset_seconds: float | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PendingClipCommand":
        return cls(
            command_id=str(value["command_id"]),
            event_id=str(value["event_id"]),
            captured_at=str(value["captured_at"]),
            before_seconds=float(value["before_seconds"]),
            after_seconds=float(value["after_seconds"]),
            clip_path=str(value["clip_path"]) if value.get("clip_path") else None,
            source_video_name=str(value["source_video_name"]) if value.get("source_video_name") else None,
            source_video_started_at_seconds=float(value["source_video_started_at_seconds"]) if value.get("source_video_started_at_seconds") is not None else None,
            source_video_ended_at_seconds=float(value["source_video_ended_at_seconds"]) if value.get("source_video_ended_at_seconds") is not None else None,
            source_video_offset_seconds=float(value["source_video_offset_seconds"]) if value.get("source_video_offset_seconds") is not None else None,
        )


class PendingClipCommandStore:
    """Persist clip work across an agent restart without trusting server delivery state."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[PendingClipCommand]:
        if not self.path.exists():
            return []
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(value, list):
                raise ValueError("Expected a JSON list")
            return [PendingClipCommand.from_dict(item) for item in value]
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RuntimeError(f"Unable to read pending commands from {self.path}") from error

    def save(self, commands: list[PendingClipCommand]) -> None:
        _write_json_atomically(self.path, [asdict(command) for command in commands])
