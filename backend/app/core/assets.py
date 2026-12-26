"""Unified media asset registry shared across music, image, and video modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import ErrorCode, GenerationError


class AssetKind(str, Enum):
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class MediaAsset(BaseModel):
    """First-class asset record enabling cross-module chaining (e.g. image -> video)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "ast_7c41d9e02b1f",
                "project_id": "launch-trailer",
                "user_id": "dev-user",
                "kind": "audio",
                "mime_type": "audio/mpeg",
                "storage_key": "projects/launch-trailer/speech/ast_7c41d9e02b1f.mp3",
                "size_bytes": 184320,
                "download_url": "/api/v1/assets/ast_7c41d9e02b1f/content",
                "provider": "elevenlabs",
                "model_id": "eleven_v4",
                "provider_ref_id": "req_eleven_99a1",
                "duration_ms": 12000,
                "width": None,
                "height": None,
                "prompt": "[warm, measured] Every great video starts with a clear story.",
                "parent_asset_ids": [],
                "metadata": {
                    "audio_subtype": "voiceover",
                    "language": "en",
                    "voice_id": "JBFqnCBsd6RMkjVDRZzb",
                    "voice_name": "George",
                },
                "created_at": "2026-12-26T18:00:00Z",
            }
        }
    )

    id: str = Field(default_factory=lambda: f"ast_{uuid4().hex[:12]}")
    project_id: str
    user_id: str
    kind: AssetKind
    mime_type: str
    storage_key: str
    size_bytes: int
    download_url: str
    provider: str
    model_id: str
    provider_ref_id: str | None = None
    duration_ms: int | None = None
    width: int | None = None
    height: int | None = None
    prompt: str | None = None
    parent_asset_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InMemoryAssetRepository:
    """In-memory asset store (replace with Postgres/Firestore repository in production)."""

    def __init__(self) -> None:
        self._assets: dict[str, MediaAsset] = {}

    def save(self, asset: MediaAsset) -> MediaAsset:
        self._assets[asset.id] = asset
        return asset

    def get(self, asset_id: str, *, user_id: str) -> MediaAsset:
        asset = self._assets.get(asset_id)
        if asset is None or asset.user_id != user_id:
            raise GenerationError(
                ErrorCode.NOT_FOUND,
                f"Asset '{asset_id}' was not found.",
                http_status=404,
            )
        return asset

    def list_for_project(
        self,
        project_id: str,
        *,
        user_id: str,
        kind: AssetKind | None = None,
    ) -> list[MediaAsset]:
        items = [
            asset
            for asset in self._assets.values()
            if asset.project_id == project_id
            and asset.user_id == user_id
            and (kind is None or asset.kind == kind)
        ]
        items.sort(key=lambda item: item.created_at, reverse=True)
        return items
