from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class AgentIdentity:
    """Сохраняемые данные регистрации либо уже привязанного агента."""

    agent_id: str | None = None
    device_token: str | None = None

    @property
    def registered(self) -> bool:
        """Проверить наличие постоянного идентификатора и device token."""
        return bool(self.agent_id and self.device_token)


class AgentStateStore:
    """Файловое хранилище регистрационного состояния edge-агента."""

    def __init__(self, path: Path) -> None:
        """Привязать хранилище к локальному JSON-файлу агента."""
        self.path = path

    def load(self) -> AgentIdentity:
        """Загрузить состояние или вернуть пустую идентичность при первом старте."""
        if not self.path.exists():
            return AgentIdentity()
        return AgentIdentity(**json.loads(self.path.read_text(encoding="utf-8")))

    def save(self, identity: AgentIdentity) -> None:
        """Атомарно сохранить состояние, не оставляя частично записанный JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(identity), indent=2), encoding="utf-8")
        os.replace(temporary, self.path)
