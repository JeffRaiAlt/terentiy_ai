"""Постоянное файловое хранилище immutable media, заменяемое object storage."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from terentiy_server.domain.types import MediaKind


@dataclass(frozen=True)
class StoredMedia:
    """Результат записи, достаточный для атомарного создания ``media_assets``."""
    storage_key: str
    byte_size: int
    sha256: str


class FileSystemMediaStorage:
    """Хранить JPEG/MP4 под настроенным корнем volume без доступа наружу.

    Сервисный слой сохраняет metadata и storage_key в одной DB-транзакции;
    storage отвечает только за байты. Такая граница позволит заменить этот класс
    S3/MinIO-адаптером, не меняя queue или API.
    """

    def __init__(self, root_directory: Path) -> None:
        self.root_directory = root_directory

    def put(self, media_id: str, kind: MediaKind, extension: str, content: bytes) -> StoredMedia:
        """Записать immutable media атомарной заменой временного файла.

        Сначала пишем ``*.tmp`` рядом с назначением, затем ``replace``. Читатель
        никогда не увидит частично записанный JPEG/MP4, даже при остановке процесса.
        """
        if kind not in set(MediaKind):
            raise ValueError(f"Unsupported media kind: {kind}")
        if extension not in {".jpg", ".mp4"}:
            raise ValueError(f"Unsupported media extension: {extension}")
        storage_key = f"{kind}/{media_id[:2]}/{media_id}{extension}"
        destination = self._resolve(storage_key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(destination)
        return StoredMedia(storage_key, len(content), hashlib.sha256(content).hexdigest())

    def read(self, storage_key: str) -> bytes:
        return self._resolve(storage_key).read_bytes()

    def delete(self, storage_key: str) -> None:
        self._resolve(storage_key).unlink(missing_ok=True)

    def _resolve(self, storage_key: str) -> Path:
        """Разрешить ключ и запретить path traversal за пределы storage root."""
        candidate = (self.root_directory / storage_key).resolve()
        root = self.root_directory.resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError("Media storage path escaped configured root")
        return candidate
