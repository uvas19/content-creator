"""Video generation service with cross-module image-to-video asset chaining."""

from __future__ import annotations

from uuid import uuid4

from app.core.assets import AssetKind, InMemoryAssetRepository, MediaAsset
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import GenerationJob, JobManager, Modality
from app.core.storage import StorageBackend
from app.modules.video.providers.base import ReferenceImageInput, VideoProvider
from app.modules.video.schemas import GenerateVideoJobRequest


class VideoService:
    """Orchestrates video generation providers, asset chaining, storage, and async jobs."""

    def __init__(
        self,
        *,
        providers: dict[str, VideoProvider],
        storage: StorageBackend,
        assets: InMemoryAssetRepository,
        jobs: JobManager,
    ) -> None:
        self._providers = providers
        self._storage = storage
        self._assets = assets
        self._jobs = jobs

    def _get_provider(self, name: str) -> VideoProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown video provider '{name}'. Available: {sorted(self._providers)}.",
                http_status=400,
            )
        return provider

    def enqueue_generate(
        self,
        *,
        project_id: str,
        user_id: str,
        req: GenerateVideoJobRequest,
        idempotency_key: str | None = None,
    ) -> GenerationJob:
        provider = self._get_provider(req.provider)
        model_id = req.model_id or provider.default_model_id

        # Validate reference image asset up front before reserving credits
        ref_asset: MediaAsset | None = None
        if req.reference_image_asset_id is not None:
            ref_asset = self._assets.get(req.reference_image_asset_id, user_id=user_id)
            if ref_asset.kind != AssetKind.IMAGE:
                raise GenerationError(
                    ErrorCode.VALIDATION_ERROR,
                    f"Asset '{ref_asset.id}' is of kind '{ref_asset.kind.value}', expected 'image'.",
                    http_status=400,
                )

        async def _work() -> MediaAsset:
            ref_input: ReferenceImageInput | None = None
            parent_ids: list[str] = []
            if ref_asset is not None:
                image_bytes = await self._storage.get_bytes(ref_asset.storage_key)
                ref_input = ReferenceImageInput(
                    image_bytes=image_bytes,
                    mime_type=ref_asset.mime_type,
                )
                parent_ids.append(ref_asset.id)

            result = await provider.generate(
                prompt=req.prompt,
                aspect_ratio=req.aspect_ratio,
                duration_seconds=req.duration_seconds,
                reference_image=ref_input,
                model_id=model_id,
            )
            asset_id = f"ast_{uuid4().hex[:12]}"
            key = f"projects/{project_id}/videos/{asset_id}.{result.file_extension}"
            stored = await self._storage.put_bytes(
                key,
                result.video_bytes,
                content_type=result.mime_type,
            )
            asset = MediaAsset(
                id=asset_id,
                project_id=project_id,
                user_id=user_id,
                kind=AssetKind.VIDEO,
                mime_type=result.mime_type,
                storage_key=stored.key,
                size_bytes=stored.size_bytes,
                download_url=self._storage.get_download_url(asset_id, stored.key),
                provider=provider.name,
                model_id=result.model_id,
                provider_ref_id=result.provider_ref_id,
                duration_ms=result.duration_ms,
                prompt=req.prompt,
                parent_asset_ids=parent_ids,
                metadata={
                    "aspect_ratio": req.aspect_ratio,
                    "duration_seconds": req.duration_seconds,
                },
            )
            return self._assets.save(asset)

        return self._jobs.enqueue(
            project_id=project_id,
            user_id=user_id,
            modality=Modality.VIDEO,
            provider=provider.name,
            model_id=model_id,
            credit_cost=provider.credit_cost,
            work_fn=_work,
            idempotency_key=idempotency_key,
        )
