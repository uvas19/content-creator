"""Object storage abstraction for generated images, audio, and video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Protocol


@dataclass(frozen=True)
class StoredObject:
    key: str
    size_bytes: int
    content_type: str


class StorageBackend(Protocol):
    """Protocol implemented by local dev storage or cloud object stores (GCS/S3/R2)."""

    async def put_bytes(self, key: str, data: bytes, *, content_type: str) -> StoredObject: ...

    async def put_stream(
        self,
        key: str,
        chunks: AsyncIterator[bytes],
        *,
        content_type: str,
    ) -> StoredObject: ...

    async def get_bytes(self, key: str) -> bytes: ...

    def get_download_url(self, asset_id: str, key: str) -> str: ...


class LocalStorageBackend:
    """Filesystem-backed storage adapter for local development and testing."""

    def __init__(self, root_dir: Path, *, api_prefix: str = "/api/v1") -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.api_prefix = api_prefix.rstrip("/")

    def _resolve_path(self, key: str) -> Path:
        candidate = (self.root_dir / key.lstrip("/")).resolve()
        if self.root_dir not in candidate.parents and candidate != self.root_dir:
            raise ValueError(f"Unsafe storage key: {key}")
        return candidate

    async def put_bytes(self, key: str, data: bytes, *, content_type: str) -> StoredObject:
        target = self._resolve_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return StoredObject(key=key, size_bytes=len(data), content_type=content_type)

    async def put_stream(
        self,
        key: str,
        chunks: AsyncIterator[bytes],
        *,
        content_type: str,
    ) -> StoredObject:
        target = self._resolve_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with target.open("wb") as handle:
            async for chunk in chunks:
                if chunk:
                    handle.write(chunk)
                    size += len(chunk)
        return StoredObject(key=key, size_bytes=size, content_type=content_type)

    async def get_bytes(self, key: str) -> bytes:
        target = self._resolve_path(key)
        if not target.exists():
            raise FileNotFoundError(f"Object not found for key: {key}")
        return target.read_bytes()

    def get_download_url(self, asset_id: str, key: str) -> str:
        return f"{self.api_prefix}/assets/{asset_id}/content"
