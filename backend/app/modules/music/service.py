"""Music orchestration service integrating providers, storage, assets, and jobs."""

from __future__ import annotations

import math
from uuid import uuid4

from app.core.assets import AssetKind, InMemoryAssetRepository, MediaAsset
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import GenerationJob, JobManager, Modality
from app.core.storage import StorageBackend
from app.modules.music.presets import load_music_presets
from app.modules.music.providers.base import MusicProvider
from app.modules.music.schemas import (
    ComposeMusicJobRequest,
    CompositionPlanDTO,
    CreateMusicPlanRequest,
    MusicPresetDTO,
)


def estimate_music_credits(duration_ms: int | None) -> int:
    """Estimate credit cost (~15 credits per minute, minimum 10 credits)."""
    if duration_ms is None:
        return 15
    return max(10, math.ceil((duration_ms / 60_000) * 15))


class MusicService:
    """Coordinates music providers, object storage, media asset registry, and async jobs."""

    def __init__(
        self,
        *,
        providers: dict[str, MusicProvider],
        storage: StorageBackend,
        assets: InMemoryAssetRepository,
        jobs: JobManager,
    ) -> None:
        self._providers = providers
        self._storage = storage
        self._assets = assets
        self._jobs = jobs
        self._presets = load_music_presets()

    def list_presets(self) -> list[MusicPresetDTO]:
        return list(self._presets)

    def _get_provider(self, name: str) -> MusicProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown music provider '{name}'. Available: {sorted(self._providers)}.",
                http_status=400,
            )
        return provider

    async def create_plan(self, req: CreateMusicPlanRequest) -> CompositionPlanDTO:
        provider = self._get_provider(req.provider)
        return await provider.create_plan(
            prompt=req.prompt,
            duration_ms=req.duration_ms,
            source_plan=req.source_plan,
            model_id=req.model_id,
        )

    def enqueue_compose(
        self,
        *,
        project_id: str,
        user_id: str,
        req: ComposeMusicJobRequest,
        idempotency_key: str | None = None,
    ) -> GenerationJob:
        provider = self._get_provider(req.provider)
        model_id = req.model_id or provider.default_model_id
        duration_ms = (
            req.composition_plan.total_duration_ms
            if req.composition_plan is not None
            else req.duration_ms
        )
        credit_cost = estimate_music_credits(duration_ms)

        async def _work() -> MediaAsset:
            result = await provider.compose(
                prompt=req.prompt,
                composition_plan=req.composition_plan,
                duration_ms=req.duration_ms,
                force_instrumental=req.force_instrumental,
                output_format=req.output_format,
                seed=req.seed,
                sign_with_c2pa=req.sign_with_c2pa,
                model_id=model_id,
            )
            asset_id = f"ast_{uuid4().hex[:12]}"
            key = f"projects/{project_id}/audio/{asset_id}.{result.file_extension}"
            stored = await self._storage.put_bytes(
                key,
                result.audio_bytes,
                content_type=result.mime_type,
            )
            metadata: dict[str, object] = {"audio_subtype": "music"}
            if req.composition_plan is not None:
                metadata["composition_plan"] = req.composition_plan.model_dump()
            asset = MediaAsset(
                id=asset_id,
                project_id=project_id,
                user_id=user_id,
                kind=AssetKind.AUDIO,
                mime_type=result.mime_type,
                storage_key=stored.key,
                size_bytes=stored.size_bytes,
                download_url=self._storage.get_download_url(asset_id, stored.key),
                provider=provider.name,
                model_id=result.model_id,
                provider_ref_id=result.provider_ref_id,
                duration_ms=result.duration_ms,
                prompt=req.prompt,
                metadata=metadata,
            )
            return self._assets.save(asset)

        return self._jobs.enqueue(
            project_id=project_id,
            user_id=user_id,
            modality=Modality.MUSIC,
            provider=provider.name,
            model_id=model_id,
            credit_cost=credit_cost,
            work_fn=_work,
            idempotency_key=idempotency_key,
        )
