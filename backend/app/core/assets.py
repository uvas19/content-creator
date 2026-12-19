"""Unified media asset registry shared across music, image, and video modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.core.errors import ErrorCode, GenerationError


class AssetKind(str, Enum):
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class MediaAsset(BaseModel):
    """First-class asset record enabling cross-module chaining (e.g. image -> video)."""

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
