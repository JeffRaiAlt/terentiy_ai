"""Local mobile session state; the PIN is deliberately never persisted."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class MobileSession:
    access_token: str
    household_id: str


class MobileSessionStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> MobileSession | None:
        if not self.path.is_file():
            return None
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            token = str(value["access_token"])
            household_id = str(value["household_id"])
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RuntimeError(f"Unable to read mobile session from {self.path}") from error
        if not token or not household_id:
            raise RuntimeError(f"Invalid mobile session in {self.path}")
        return MobileSession(token, household_id)

    def save(self, session: MobileSession) -> None:
        if not session.access_token or not session.household_id:
            raise ValueError("Session token and household ID must not be empty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(asdict(session), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary_path.replace(self.path)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
