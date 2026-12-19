"""Image generation service coordinating Nano Banana, OpenAI, storage, assets, and jobs."""

from __future__ import annotations

from uuid import uuid4

from app.core.assets import AssetKind, InMemoryAssetRepository, MediaAsset
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import GenerationJob, JobManager, Modality
from app.core.storage import StorageBackend
from app.modules.images.providers.base import ImageProvider
from app.modules.images.schemas import GenerateImageJobRequest


class ImageService:
    """Orchestrates multi-provider image generation and persists resulting MediaAssets."""

    def __init__(
        self,
        *,
        providers: dict[str, ImageProvider],
        storage: StorageBackend,
        assets: InMemoryAssetRepository,
        jobs: JobManager,
    ) -> None:
        self._providers = providers
        self._storage = storage
        self._assets = assets
        self._jobs = jobs

    def _get_provider(self, name: str) -> ImageProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown image provider '{name}'. Available: {sorted(self._providers)}.",
                http_status=400,
            )
        return provider

    def enqueue_generate(
        self,
        *,
        project_id: str,
        user_id: str,
        req: GenerateImageJobRequest,
        idempotency_key: str | None = None,
    ) -> GenerationJob:
        provider = self._get_provider(req.provider)
        model_id = req.model_id or provider.default_model_id

        async def _work() -> MediaAsset:
            result = await provider.generate(
                prompt=req.prompt,
                aspect_ratio=req.aspect_ratio,
                quality=req.quality,
                model_id=model_id,
            )
            asset_id = f"ast_{uuid4().hex[:12]}"
            key = f"projects/{project_id}/images/{asset_id}.{result.file_extension}"
            stored = await self._storage.put_bytes(
                key,
                result.image_bytes,
                content_type=result.mime_type,
            )
            asset = MediaAsset(
                id=asset_id,
                project_id=project_id,
                user_id=user_id,
                kind=AssetKind.IMAGE,
                mime_type=result.mime_type,
                storage_key=stored.key,
                size_bytes=stored.size_bytes,
                download_url=self._storage.get_download_url(asset_id, stored.key),
                provider=provider.name,
                model_id=result.model_id,
                provider_ref_id=result.provider_ref_id,
                width=result.width,
                height=result.height,
                prompt=req.prompt,
                metadata={"aspect_ratio": req.aspect_ratio, "quality": req.quality},
            )
            return self._assets.save(asset)

        return self._jobs.enqueue(
            project_id=project_id,
            user_id=user_id,
            modality=Modality.IMAGE,
            provider=provider.name,
            model_id=model_id,
            credit_cost=provider.credit_cost,
            work_fn=_work,
            idempotency_key=idempotency_key,
        )
