"""End-to-end production orchestrator wiring Speech, Music, Images, Video Clips, and ffmpeg Stitching."""

from __future__ import annotations

import asyncio
import importlib.util
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.assets import AssetKind, InMemoryAssetRepository, MediaAsset
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import GenerationJob, JobManager, Modality
from app.core.storage import StorageBackend
from app.modules.images.providers.base import ImageProvider, ImageReferenceInput
from app.modules.music.providers.base import MusicProvider
from app.modules.production.schemas import (
    CreateProductionJobRequest,
    ProductionImagesSpec,
    ProductionMusicSpec,
    ProductionTtsSpec,
    ProductionVideoClipSpec,
)
from app.modules.speech.providers.base import SpeechProvider
from app.modules.speech.schemas import detect_script_language
from app.modules.speech.service import estimate_speech_credits
from app.modules.video.providers.base import ReferenceImageInput, VideoProvider

MUSIC_CREDIT_COST = 15
_NONE_TOKENS = {"", "none", "null", "nil", "-", "auto"}
_NO_CHAIN_TOKENS = {"no_chain", "no-chain", "nochain", "skip_chain", "unanchored"}


@dataclass(frozen=True)
class _InMemoryMediaBlob:
    asset: MediaAsset
    raw_bytes: bytes
    file_extension: str


def _slugify_handle(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or "item"


def _load_repo_script(script_filename: str) -> Any:
    scripts_dir = Path(__file__).resolve().parents[4] / "scripts"
    module_path = scripts_dir / script_filename
    module_key = f"_cc_backend_script_{module_path.stem}"
    if module_key in sys.modules:
        return sys.modules[module_key]
    if not module_path.is_file():
        raise GenerationError(
            ErrorCode.PROVIDER_ERROR,
            f"Required stitch/frame helper script not found at {module_path}.",
            http_status=500,
            provider="production",
        )
    spec = importlib.util.spec_from_file_location(module_key, module_path)
    if spec is None or spec.loader is None:
        raise GenerationError(
            ErrorCode.PROVIDER_ERROR,
            f"Failed to load helper script {module_path}.",
            http_status=500,
            provider="production",
        )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_key] = mod
    spec.loader.exec_module(mod)
    return mod


class ProductionService:
    """Orchestrates multi-stage video productions across Speech, Music, Images, Video, and ffmpeg."""

    def __init__(
        self,
        *,
        speech_providers: dict[str, SpeechProvider],
        music_providers: dict[str, MusicProvider],
        image_providers: dict[str, ImageProvider],
        video_providers: dict[str, VideoProvider],
        storage: StorageBackend,
        assets: InMemoryAssetRepository,
        jobs: JobManager,
    ) -> None:
        self._speech_providers = speech_providers
        self._music_providers = music_providers
        self._image_providers = image_providers
        self._video_providers = video_providers
        self._storage = storage
        self._assets = assets
        self._jobs = jobs

    def _get_speech_provider(self, name: str) -> SpeechProvider:
        prov = self._speech_providers.get(name)
        if prov is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown speech provider '{name}'. Available: {sorted(self._speech_providers)}.",
                http_status=400,
            )
        return prov

    def _get_music_provider(self, name: str) -> MusicProvider:
        prov = self._music_providers.get(name)
        if prov is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown music provider '{name}'. Available: {sorted(self._music_providers)}.",
                http_status=400,
            )
        return prov

    def _get_image_provider(self, name: str) -> ImageProvider:
        prov = self._image_providers.get(name)
        if prov is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown image provider '{name}'. Available: {sorted(self._image_providers)}.",
                http_status=400,
            )
        return prov

    def _get_video_provider(self, name: str) -> VideoProvider:
        prov = self._video_providers.get(name)
        if prov is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown video provider '{name}'. Available: {sorted(self._video_providers)}.",
                http_status=400,
            )
        return prov

    def _validate_and_estimate(
        self,
        *,
        user_id: str,
        req: CreateProductionJobRequest,
    ) -> tuple[int, float, set[str]]:
        """Validate providers, existing assets, and `@image:*` references up front and compute credit cost."""
        total_credits = 0

        tts_active = req.tts is not None and req.tts.enabled
        music_active = req.music is not None and req.music.enabled
        images_active = req.images is not None and req.images.enabled

        if tts_active and req.tts is not None:
            if req.tts.existing_asset_id:
                ast = self._assets.get(req.tts.existing_asset_id, user_id=user_id)
                if ast.kind != AssetKind.AUDIO:
                    raise GenerationError(
                        ErrorCode.VALIDATION_ERROR,
                        f"TTS existing_asset_id '{ast.id}' must be an audio asset (got '{ast.kind.value}').",
                        http_status=400,
                    )
            else:
                self._get_speech_provider(req.tts.provider)
                total_credits += estimate_speech_credits(req.tts.text or "")

        if music_active and req.music is not None:
            if req.music.existing_asset_id:
                ast = self._assets.get(req.music.existing_asset_id, user_id=user_id)
                if ast.kind != AssetKind.AUDIO:
                    raise GenerationError(
                        ErrorCode.VALIDATION_ERROR,
                        f"Music existing_asset_id '{ast.id}' must be an audio asset (got '{ast.kind.value}').",
                        http_status=400,
                    )
            else:
                self._get_music_provider(req.music.provider)
                total_credits += MUSIC_CREDIT_COST

        valid_image_keys: set[str] = set()
        if images_active and req.images is not None:
            img_provider = self._get_image_provider(req.images.provider)
            if req.images.initial_reference_asset_id:
                init_ast = self._assets.get(req.images.initial_reference_asset_id, user_id=user_id)
                if init_ast.kind != AssetKind.IMAGE:
                    raise GenerationError(
                        ErrorCode.VALIDATION_ERROR,
                        f"initial_reference_asset_id '{init_ast.id}' must be an image asset.",
                        http_status=400,
                    )
            seen_handles: set[str] = set()
            for idx, step in enumerate(req.images.steps, start=1):
                valid_image_keys.add(str(idx))
                if step.id:
                    slug = _slugify_handle(step.id)
                    if slug in seen_handles:
                        raise GenerationError(
                            ErrorCode.VALIDATION_ERROR,
                            f"Duplicate image step id '{slug}' in images.steps.",
                            http_status=400,
                        )
                    seen_handles.add(slug)
                    valid_image_keys.add(slug)
                    valid_image_keys.add(step.id.strip())
                if step.existing_asset_id:
                    step_ast = self._assets.get(step.existing_asset_id, user_id=user_id)
                    if step_ast.kind != AssetKind.IMAGE:
                        raise GenerationError(
                            ErrorCode.VALIDATION_ERROR,
                            f"Image step #{idx} existing_asset_id '{step_ast.id}' must be an image asset.",
                            http_status=400,
                        )
                else:
                    total_credits += img_provider.credit_cost

        vid_provider = self._get_video_provider(req.videos.provider)
        clip_count = len(req.videos.clips)
        total_credits += clip_count * vid_provider.credit_cost

        for c_idx, clip in enumerate(req.videos.clips, start=1):
            for field_name, raw_ref in (("start_image", clip.start_image), ("end_image", clip.end_image)):
                if not raw_ref:
                    continue
                token = raw_ref.strip()
                if token.lower() in _NONE_TOKENS or token.lower() in _NO_CHAIN_TOKENS:
                    continue
                if token.startswith("@image:"):
                    key = token[len("@image:") :].strip()
                    if not images_active:
                        raise GenerationError(
                            ErrorCode.VALIDATION_ERROR,
                            f"videos.clips[{c_idx}].{field_name} references '{token}', "
                            "but the 'images' stage is disabled.",
                            http_status=400,
                        )
                    if key not in valid_image_keys and _slugify_handle(key) not in valid_image_keys:
                        raise GenerationError(
                            ErrorCode.VALIDATION_ERROR,
                            f"videos.clips[{c_idx}].{field_name} references unknown handle '{token}'. "
                            f"Available @image handles: {sorted(valid_image_keys)}.",
                            http_status=400,
                        )
                elif token.startswith("@asset:") or token.startswith("ast_"):
                    asset_id = token[len("@asset:") :].strip() if token.startswith("@asset:") else token
                    ref_ast = self._assets.get(asset_id, user_id=user_id)
                    if ref_ast.kind != AssetKind.IMAGE:
                        raise GenerationError(
                            ErrorCode.VALIDATION_ERROR,
                            f"Asset '{asset_id}' in videos.clips[{c_idx}].{field_name} must be an image.",
                            http_status=400,
                        )
                else:
                    raise GenerationError(
                        ErrorCode.VALIDATION_ERROR,
                        f"Unsupported frame reference '{token}' in videos.clips[{c_idx}].{field_name}. "
                        "Use '@image:<id>', '@asset:<asset_id>', or 'none'.",
                        http_status=400,
                    )

        # Validate crossfade, per-clip post-speed durations, & ffmpeg availability when needed
        post_speed_durations = [c.duration_seconds / c.speed for c in req.videos.clips]
        any_speed_change = any(abs(c.speed - 1.0) > 1e-6 for c in req.videos.clips)
        eff_cf = (
            req.stitch.crossfade_seconds
            if (req.stitch.enabled and clip_count >= 2)
            else 0.0
        )
        if eff_cf > 0:
            shortest = min(post_speed_durations)
            if eff_cf >= shortest:
                raise GenerationError(
                    ErrorCode.VALIDATION_ERROR,
                    f"stitch.crossfade_seconds ({eff_cf}s) must be smaller than the shortest post-speed clip duration ({shortest:.2f}s).",
                    http_status=400,
                )

        needs_ffmpeg = req.videos.chain_last_frame or (
            req.stitch.enabled
            and (clip_count >= 2 or tts_active or music_active or any_speed_change)
        )
        if needs_ffmpeg and shutil.which("ffmpeg") is None:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "ffmpeg is required on the server PATH for multi-clip stitching, speed re-timing, audio mixing, or last-frame chaining.",
                http_status=503,
                provider="ffmpeg",
            )

        expected_timeline = sum(post_speed_durations) - max(0, clip_count - 1) * eff_cf
        return total_credits, round(max(0.25, expected_timeline), 3), valid_image_keys

    def enqueue_production(
        self,
        *,
        project_id: str,
        user_id: str,
        req: CreateProductionJobRequest,
        idempotency_key: str | None = None,
    ) -> GenerationJob:
        credit_cost, expected_timeline_sec, _ = self._validate_and_estimate(
            user_id=user_id,
            req=req,
        )
        vid_provider = self._get_video_provider(req.videos.provider)
        primary_model_id = req.videos.model_id or vid_provider.default_model_id
        prod_slug = _slugify_handle(req.production_name)

        tts_active = req.tts is not None and req.tts.enabled
        music_active = req.music is not None and req.music.enabled
        images_active = req.images is not None and req.images.enabled
        stitch_active = req.stitch.enabled

        stage_tracker: dict[str, Any] = {
            "production_name": prod_slug,
            "expected_timeline_seconds": expected_timeline_sec,
            "current_stage": "queued",
            "stages": {
                "tts": {"status": "queued" if tts_active else "skipped", "asset_id": None},
                "music": {"status": "queued" if music_active else "skipped", "asset_id": None},
                "images": {
                    "status": "queued" if images_active else "skipped",
                    "count": len(req.images.steps) if (images_active and req.images) else 0,
                    "completed": 0,
                    "asset_ids": [],
                },
                "videos": {
                    "status": "queued",
                    "count": len(req.videos.clips),
                    "completed": 0,
                    "asset_ids": [],
                },
                "stitch": {"status": "queued" if stitch_active else "skipped", "asset_id": None},
            },
        }

        def _mark_stage(stage: str, **updates: Any) -> None:
            stage_obj = stage_tracker["stages"][stage]
            stage_obj.update(updates)
            stage_obj["updated_at"] = datetime.now(timezone.utc).isoformat()

        async def _load_existing_blob(asset_id: str, default_ext: str) -> _InMemoryMediaBlob:
            ast = self._assets.get(asset_id, user_id=user_id)
            raw = await self._storage.get_bytes(ast.storage_key)
            ext = Path(ast.storage_key).suffix.lstrip(".") or default_ext
            return _InMemoryMediaBlob(asset=ast, raw_bytes=raw, file_extension=ext)

        async def _run_tts(spec: ProductionTtsSpec) -> _InMemoryMediaBlob:
            _mark_stage("tts", status="processing")
            if spec.existing_asset_id:
                blob = await _load_existing_blob(spec.existing_asset_id, "mp3")
                _mark_stage("tts", status="completed", asset_id=blob.asset.id)
                return blob

            provider = self._get_speech_provider(spec.provider)
            text = (spec.text or "").strip()
            lang = (
                spec.language_code.strip().lower()
                if spec.language_code and spec.language_code.strip()
                else detect_script_language(text)
            )
            voice_id = (spec.voice_id or "").strip()
            if not voice_id:
                profiles = provider.get_voice_profiles()
                voice_id = (
                    profiles.configured_voices.get(lang)
                    or profiles.recommended_voices.get(lang)
                    or profiles.recommended_voices.get("en")
                    or "JBFqnCBsd6RMkjVDRZzb"
                )

            res = await provider.synthesize(
                voice_id=voice_id,
                text=text,
                model_id=spec.model_id or provider.default_model_id,
                language_code=lang,
                output_format=spec.output_format,
                voice_settings=spec.voice_settings,
                seed=spec.seed,
            )
            asset_id = f"ast_{uuid4().hex[:12]}"
            key = f"projects/{project_id}/speech/{asset_id}.{res.file_extension}"
            stored = await self._storage.put_bytes(key, res.audio_bytes, content_type=res.mime_type)
            asset = self._assets.save(
                MediaAsset(
                    id=asset_id,
                    project_id=project_id,
                    user_id=user_id,
                    kind=AssetKind.AUDIO,
                    mime_type=res.mime_type,
                    storage_key=stored.key,
                    size_bytes=stored.size_bytes,
                    download_url=self._storage.get_download_url(asset_id, stored.key),
                    provider=provider.name,
                    model_id=res.model_id,
                    provider_ref_id=res.provider_ref_id,
                    duration_ms=res.duration_ms,
                    prompt=text,
                    metadata={
                        "audio_subtype": "voiceover",
                        "voice_id": voice_id,
                        "language_code": lang,
                        "production_name": prod_slug,
                        "production_role": "voiceover",
                    },
                )
            )
            _mark_stage("tts", status="completed", asset_id=asset.id)
            return _InMemoryMediaBlob(asset=asset, raw_bytes=res.audio_bytes, file_extension=res.file_extension)

        async def _run_music(spec: ProductionMusicSpec) -> _InMemoryMediaBlob:
            _mark_stage("music", status="processing")
            if spec.existing_asset_id:
                blob = await _load_existing_blob(spec.existing_asset_id, "mp3")
                _mark_stage("music", status="completed", asset_id=blob.asset.id)
                return blob

            provider = self._get_music_provider(spec.provider)
            auto_duration_ms = max(3_000, min(600_000, int(round(expected_timeline_sec * 1000.0))))
            window_ms = (
                max(3_000, min(600_000, int(round(spec.duration_seconds * 1000.0))))
                if spec.duration_seconds
                else None
            )
            target_duration_ms = (
                spec.composition_plan.total_duration_ms
                if spec.composition_plan is not None
                else (spec.duration_ms or window_ms or auto_duration_ms)
            )
            res = await provider.compose(
                prompt=spec.prompt,
                composition_plan=spec.composition_plan,
                duration_ms=None if spec.composition_plan is not None else target_duration_ms,
                force_instrumental=spec.force_instrumental,
                output_format=spec.output_format,
                seed=spec.seed,
                model_id=spec.model_id or provider.default_model_id,
            )
            asset_id = f"ast_{uuid4().hex[:12]}"
            key = f"projects/{project_id}/music/{asset_id}.{res.file_extension}"
            stored = await self._storage.put_bytes(key, res.audio_bytes, content_type=res.mime_type)
            asset = self._assets.save(
                MediaAsset(
                    id=asset_id,
                    project_id=project_id,
                    user_id=user_id,
                    kind=AssetKind.AUDIO,
                    mime_type=res.mime_type,
                    storage_key=stored.key,
                    size_bytes=stored.size_bytes,
                    download_url=self._storage.get_download_url(asset_id, stored.key),
                    provider=provider.name,
                    model_id=res.model_id,
                    provider_ref_id=res.provider_ref_id,
                    duration_ms=res.duration_ms or target_duration_ms,
                    prompt=spec.prompt,
                    metadata={
                        "audio_subtype": "music",
                        "force_instrumental": spec.force_instrumental,
                        "production_name": prod_slug,
                        "production_role": "music",
                    },
                )
            )
            _mark_stage("music", status="completed", asset_id=asset.id)
            return _InMemoryMediaBlob(asset=asset, raw_bytes=res.audio_bytes, file_extension=res.file_extension)

        async def _run_images(
            spec: ProductionImagesSpec,
        ) -> tuple[list[_InMemoryMediaBlob], dict[str, _InMemoryMediaBlob]]:
            _mark_stage("images", status="processing", completed=0)
            provider = self._get_image_provider(spec.provider)
            ordered: list[_InMemoryMediaBlob] = []
            registry: dict[str, _InMemoryMediaBlob] = {}
            asset_ids: list[str] = []

            prev_ref: ImageReferenceInput | None = None
            prev_asset_id: str | None = None
            if spec.initial_reference_asset_id:
                seed_blob = await _load_existing_blob(spec.initial_reference_asset_id, "png")
                prev_ref = ImageReferenceInput(
                    image_bytes=seed_blob.raw_bytes,
                    mime_type=seed_blob.asset.mime_type,
                )
                prev_asset_id = seed_blob.asset.id

            for idx, step in enumerate(spec.steps, start=1):
                if step.existing_asset_id:
                    blob = await _load_existing_blob(step.existing_asset_id, "png")
                else:
                    step_ref = prev_ref if spec.mode == "chained_series" else None
                    res = await provider.generate(
                        prompt=(step.prompt or "").strip(),
                        aspect_ratio=req.aspect_ratio,
                        quality=spec.quality,
                        model_id=spec.model_id or provider.default_model_id,
                        reference_image=step_ref,
                    )
                    asset_id = f"ast_{uuid4().hex[:12]}"
                    key = f"projects/{project_id}/images/{asset_id}.{res.file_extension}"
                    stored = await self._storage.put_bytes(
                        key, res.image_bytes, content_type=res.mime_type
                    )
                    parent_ids = [prev_asset_id] if (spec.mode == "chained_series" and prev_asset_id) else []
                    asset = self._assets.save(
                        MediaAsset(
                            id=asset_id,
                            project_id=project_id,
                            user_id=user_id,
                            kind=AssetKind.IMAGE,
                            mime_type=res.mime_type,
                            storage_key=stored.key,
                            size_bytes=stored.size_bytes,
                            download_url=self._storage.get_download_url(asset_id, stored.key),
                            provider=provider.name,
                            model_id=res.model_id,
                            provider_ref_id=res.provider_ref_id,
                            width=res.width,
                            height=res.height,
                            prompt=step.prompt,
                            parent_asset_ids=parent_ids,
                            metadata={
                                "aspect_ratio": req.aspect_ratio,
                                "step_index": idx,
                                "step_id": step.id,
                                "production_name": prod_slug,
                                "production_role": "keyframe",
                            },
                        )
                    )
                    blob = _InMemoryMediaBlob(
                        asset=asset,
                        raw_bytes=res.image_bytes,
                        file_extension=res.file_extension,
                    )

                ordered.append(blob)
                asset_ids.append(blob.asset.id)
                registry[str(idx)] = blob
                if step.id:
                    registry[step.id.strip()] = blob
                    registry[_slugify_handle(step.id)] = blob

                prev_ref = ImageReferenceInput(
                    image_bytes=blob.raw_bytes,
                    mime_type=blob.asset.mime_type,
                )
                prev_asset_id = blob.asset.id
                _mark_stage("images", completed=idx, asset_ids=list(asset_ids))

            _mark_stage("images", status="completed", completed=len(ordered), asset_ids=asset_ids)
            return ordered, registry

        async def _resolve_frame_ref(
            raw_token: str | None,
            *,
            image_registry: dict[str, _InMemoryMediaBlob],
        ) -> tuple[ReferenceImageInput | None, str | None, bool]:
            """Return `(ReferenceImageInput | None, parent_asset_id | None, opted_out_of_chain)`."""
            if not raw_token:
                return None, None, False
            cleaned = raw_token.strip()
            low = cleaned.lower()
            if low in _NO_CHAIN_TOKENS:
                return None, None, True
            if low in _NONE_TOKENS:
                return None, None, False
            if cleaned.startswith("@image:"):
                key = cleaned[len("@image:") :].strip()
                blob = image_registry.get(key) or image_registry.get(_slugify_handle(key))
                if blob is None:
                    raise GenerationError(
                        ErrorCode.VALIDATION_ERROR,
                        f"Unresolved generated image handle '{cleaned}'.",
                        http_status=400,
                    )
                return (
                    ReferenceImageInput(image_bytes=blob.raw_bytes, mime_type=blob.asset.mime_type),
                    blob.asset.id,
                    False,
                )
            asset_id = cleaned[len("@asset:") :].strip() if cleaned.startswith("@asset:") else cleaned
            blob = await _load_existing_blob(asset_id, "png")
            return (
                ReferenceImageInput(image_bytes=blob.raw_bytes, mime_type=blob.asset.mime_type),
                blob.asset.id,
                False,
            )

        def _extract_last_frame_png_bytes(video_bytes: bytes) -> bytes:
            vseries_mod = _load_repo_script("generate_video_series.py")
            with tempfile.TemporaryDirectory(prefix="prod_last_frame_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                clip_path = tmp_root / "clip.mp4"
                png_path = tmp_root / "last_frame.png"
                clip_path.write_bytes(video_bytes)
                vseries_mod.extract_last_video_frame(clip_path, png_path)
                return png_path.read_bytes()

        async def _work() -> MediaAsset:
            stage_tracker["current_stage"] = "upstream_tracks"

            # Phase 1: Run TTS, Music, and Images concurrently
            coros: dict[str, Any] = {}
            if tts_active and req.tts is not None:
                coros["tts"] = _run_tts(req.tts)
            if music_active and req.music is not None:
                coros["music"] = _run_music(req.music)
            if images_active and req.images is not None:
                coros["images"] = _run_images(req.images)

            tts_blob: _InMemoryMediaBlob | None = None
            music_blob: _InMemoryMediaBlob | None = None
            ordered_images: list[_InMemoryMediaBlob] = []
            image_registry: dict[str, _InMemoryMediaBlob] = {}

            if coros:
                keys = list(coros.keys())
                results = await asyncio.gather(*(coros[k] for k in keys))
                res_map = dict(zip(keys, results))
                if "tts" in res_map:
                    tts_blob = res_map["tts"]
                if "music" in res_map:
                    music_blob = res_map["music"]
                if "images" in res_map:
                    ordered_images, image_registry = res_map["images"]

            # Phase 2: Render Video Clips
            stage_tracker["current_stage"] = "videos"
            _mark_stage("videos", status="processing", completed=0)

            clips_specs = req.videos.clips
            total_clips = len(clips_specs)
            clip_blobs: list[_InMemoryMediaBlob] = []
            clip_asset_ids: list[str] = []

            async def _render_one_clip(
                idx: int,
                clip_spec: ProductionVideoClipSpec,
                chained_png_bytes: bytes | None = None,
            ) -> _InMemoryMediaBlob:
                start_ref, start_parent_id, start_no_chain = await _resolve_frame_ref(
                    clip_spec.start_image, image_registry=image_registry
                )
                end_ref, end_parent_id, _ = await _resolve_frame_ref(
                    clip_spec.end_image, image_registry=image_registry
                )

                # Apply automatic frame_pairing if requested and explicit start/end omitted
                if start_ref is None and not start_no_chain and ordered_images:
                    if req.videos.frame_pairing in {"consecutive_images", "step_start"} and (idx - 1) < len(ordered_images):
                        b = ordered_images[idx - 1]
                        start_ref = ReferenceImageInput(image_bytes=b.raw_bytes, mime_type=b.asset.mime_type)
                        start_parent_id = b.asset.id
                if end_ref is None and ordered_images:
                    if req.videos.frame_pairing == "consecutive_images" and idx < len(ordered_images):
                        b = ordered_images[idx]
                        end_ref = ReferenceImageInput(image_bytes=b.raw_bytes, mime_type=b.asset.mime_type)
                        end_parent_id = b.asset.id

                # Apply chained last frame when no explicit start frame was chosen
                used_chained_frame = False
                if (
                    start_ref is None
                    and not start_no_chain
                    and clip_spec.use_previous_last_frame is not False
                    and chained_png_bytes is not None
                ):
                    start_ref = ReferenceImageInput(
                        image_bytes=chained_png_bytes, mime_type="image/png"
                    )
                    used_chained_frame = True

                res = await vid_provider.generate(
                    prompt=clip_spec.prompt,
                    aspect_ratio=req.aspect_ratio,
                    duration_seconds=clip_spec.duration_seconds,
                    reference_image=start_ref,
                    end_reference_image=end_ref,
                    resolution=req.videos.resolution,
                    model_id=primary_model_id,
                )
                asset_id = f"ast_{uuid4().hex[:12]}"
                key = f"projects/{project_id}/videos/{asset_id}.{res.file_extension}"
                stored = await self._storage.put_bytes(
                    key, res.video_bytes, content_type=res.mime_type
                )
                parents = [pid for pid in (start_parent_id, end_parent_id) if pid]
                asset = self._assets.save(
                    MediaAsset(
                        id=asset_id,
                        project_id=project_id,
                        user_id=user_id,
                        kind=AssetKind.VIDEO,
                        mime_type=res.mime_type,
                        storage_key=stored.key,
                        size_bytes=stored.size_bytes,
                        download_url=self._storage.get_download_url(asset_id, stored.key),
                        provider=vid_provider.name,
                        model_id=res.model_id,
                        provider_ref_id=res.provider_ref_id,
                        duration_ms=res.duration_ms or (clip_spec.duration_seconds * 1000),
                        prompt=clip_spec.prompt,
                        parent_asset_ids=parents,
                        metadata={
                            "aspect_ratio": req.aspect_ratio,
                            "duration_seconds": clip_spec.duration_seconds,
                            "clip_index": idx,
                            "clip_name": clip_spec.name,
                            "chained_from_previous_clip": used_chained_frame,
                            "production_name": prod_slug,
                            "production_role": "clip",
                        },
                    )
                )
                return _InMemoryMediaBlob(
                    asset=asset,
                    raw_bytes=res.video_bytes,
                    file_extension=res.file_extension,
                )

            if req.videos.chain_last_frame and total_clips > 1:
                prev_last_frame_png: bytes | None = None
                for pos, clip_spec in enumerate(clips_specs):
                    idx = pos + 1
                    blob = await _render_one_clip(idx, clip_spec, chained_png_bytes=prev_last_frame_png)
                    clip_blobs.append(blob)
                    clip_asset_ids.append(blob.asset.id)
                    _mark_stage("videos", completed=idx, asset_ids=list(clip_asset_ids))

                    if pos + 1 < total_clips:
                        next_spec = clips_specs[pos + 1]
                        next_raw_start = (next_spec.start_image or "").strip().lower()
                        next_wants_chain = (
                            next_spec.use_previous_last_frame is not False
                            and (not next_raw_start or next_raw_start in _NONE_TOKENS)
                        )
                        if next_wants_chain:
                            try:
                                prev_last_frame_png = await asyncio.to_thread(
                                    _extract_last_frame_png_bytes, blob.raw_bytes
                                )
                            except Exception as exc:
                                raise GenerationError(
                                    ErrorCode.PROVIDER_ERROR,
                                    f"Failed to extract final frame from clip #{idx} for chaining: {exc}",
                                    http_status=500,
                                    provider="ffmpeg",
                                ) from exc
                        else:
                            prev_last_frame_png = None
            else:
                completed_counter = 0

                async def _tracked_clip(idx: int, spec: ProductionVideoClipSpec) -> _InMemoryMediaBlob:
                    nonlocal completed_counter
                    b = await _render_one_clip(idx, spec)
                    completed_counter += 1
                    _mark_stage("videos", completed=completed_counter)
                    return b

                rendered = await asyncio.gather(
                    *(_tracked_clip(idx, spec) for idx, spec in enumerate(clips_specs, start=1))
                )
                clip_blobs = list(rendered)
                clip_asset_ids = [b.asset.id for b in clip_blobs]

            _mark_stage(
                "videos",
                status="completed",
                completed=len(clip_blobs),
                asset_ids=clip_asset_ids,
            )

            # If stitching is disabled (or 1 clip at 1.0x speed with no voiceover/music), return single clip directly when possible
            has_vo_to_mix = tts_blob is not None and req.stitch.include_voiceover
            has_music_to_mix = music_blob is not None and req.stitch.include_music
            clip_speeds = [c.speed for c in clips_specs]
            any_clip_retimed = any(abs(spd - 1.0) > 1e-6 for spd in clip_speeds)
            if not stitch_active or (
                len(clip_blobs) == 1
                and not has_vo_to_mix
                and not has_music_to_mix
                and not any_clip_retimed
            ):
                _mark_stage("stitch", status="skipped", asset_id=clip_blobs[0].asset.id)
                stage_tracker["current_stage"] = "completed"
                return clip_blobs[0].asset

            # Phase 3: Master Stitch & Audio Mix via scripts/stitch_videos.py
            stage_tracker["current_stage"] = "stitch"
            _mark_stage("stitch", status="processing")

            def _execute_ffmpeg_stitch() -> tuple[bytes, float, str, dict[str, Any]]:
                stitch_mod = _load_repo_script("stitch_videos.py")
                with tempfile.TemporaryDirectory(prefix="atelier_prod_stitch_") as tmp_dir:
                    root = Path(tmp_dir)
                    staged_clips: list[Path] = []
                    for c_idx, c_blob in enumerate(clip_blobs, start=1):
                        p = root / f"clip_{c_idx:02d}.{c_blob.file_extension}"
                        p.write_bytes(c_blob.raw_bytes)
                        staged_clips.append(p)

                    vo_file: Path | None = None
                    if has_vo_to_mix and tts_blob is not None:
                        vo_file = root / f"voiceover.{tts_blob.file_extension}"
                        vo_file.write_bytes(tts_blob.raw_bytes)

                    music_file: Path | None = None
                    if has_music_to_mix and music_blob is not None:
                        music_file = root / f"music.{music_blob.file_extension}"
                        music_file.write_bytes(music_blob.raw_bytes)

                    out_mp4 = root / f"{prod_slug}_final.mp4"
                    stitch_cfg: dict[str, Any] = {
                        "mode": req.stitch.mode,
                        "crossfade_seconds": req.stitch.crossfade_seconds,
                        "transition": req.stitch.transition,
                        "clip_speeds": clip_speeds,
                        "smooth_slowmo": req.stitch.smooth_slowmo,
                        "keep_clip_audio": req.stitch.keep_clip_audio,
                        "clip_audio_volume": req.stitch.clip_audio_volume,
                        "voiceover_path": str(vo_file) if vo_file else None,
                        "voiceover_volume": req.stitch.voiceover_volume,
                        "voiceover_delay_seconds": req.stitch.voiceover_delay_seconds,
                        "music_path": str(music_file) if music_file else None,
                        "music_volume": req.stitch.music_volume,
                        "loop_music": req.stitch.loop_music,
                        "music_fade_out_seconds": req.stitch.music_fade_out_seconds,
                        "extend_to_audio": req.stitch.extend_to_audio,
                        "extend_mode": req.stitch.extend_mode,
                    }
                    if music_file is not None and req.music is not None:
                        stitch_cfg["music_start_seconds"] = req.music.start_seconds
                        if req.music.duration_seconds is not None:
                            stitch_cfg["music_duration_seconds"] = req.music.duration_seconds
                    plan = stitch_mod.prepare_stitch_plan(
                        stitch_cfg,
                        base_dir=root,
                        script_dir=root,
                        default_output_name=f"{prod_slug}_final",
                        explicit_clip_paths=staged_clips,
                        output_override=out_mp4,
                        min_clips=1,
                    )
                    stitch_mod.execute_stitch_plan(plan, dry_run=False)
                    return (
                        out_mp4.read_bytes(),
                        plan.total_duration_seconds,
                        plan.resolved_mode,
                        {
                            "video_duration_seconds": plan.video_duration_seconds,
                            "extend_mode": plan.extend_mode,
                            "extended_to_audio": plan.total_duration_seconds
                            > plan.video_duration_seconds + 0.02,
                            "music_start_seconds": plan.music_start_seconds if music_file else None,
                            "music_duration_seconds": plan.music_duration_seconds if music_file else None,
                        },
                    )

            try:
                final_bytes, final_dur_sec, resolved_mode, stitch_extras = await asyncio.to_thread(
                    _execute_ffmpeg_stitch
                )
            except GenerationError:
                raise
            except Exception as exc:
                raise GenerationError(
                    ErrorCode.PROVIDER_ERROR,
                    f"Master video stitching failed: {exc}",
                    http_status=500,
                    provider="ffmpeg",
                ) from exc

            final_asset_id = f"ast_{uuid4().hex[:12]}"
            final_key = f"projects/{project_id}/productions/{final_asset_id}.mp4"
            stored_final = await self._storage.put_bytes(
                final_key,
                final_bytes,
                content_type="video/mp4",
            )
            parent_ids: list[str] = []
            if tts_blob is not None:
                parent_ids.append(tts_blob.asset.id)
            if music_blob is not None:
                parent_ids.append(music_blob.asset.id)
            parent_ids.extend(b.asset.id for b in ordered_images)
            parent_ids.extend(clip_asset_ids)

            final_asset = self._assets.save(
                MediaAsset(
                    id=final_asset_id,
                    project_id=project_id,
                    user_id=user_id,
                    kind=AssetKind.VIDEO,
                    mime_type="video/mp4",
                    storage_key=stored_final.key,
                    size_bytes=stored_final.size_bytes,
                    download_url=self._storage.get_download_url(final_asset_id, stored_final.key),
                    provider="production_pipeline",
                    model_id=primary_model_id,
                    duration_ms=int(round(final_dur_sec * 1000.0)),
                    prompt=f"Production: {req.production_name} ({len(clip_blobs)} clip(s))",
                    parent_asset_ids=parent_ids,
                    metadata={
                        "production_name": prod_slug,
                        "production_role": "master_video",
                        "aspect_ratio": req.aspect_ratio,
                        "clip_count": len(clip_blobs),
                        "clip_speeds": clip_speeds,
                        "smooth_slowmo": req.stitch.smooth_slowmo,
                        **stitch_extras,
                        "clip_asset_ids": clip_asset_ids,
                        "keyframe_asset_ids": [b.asset.id for b in ordered_images],
                        "voiceover_asset_id": tts_blob.asset.id if tts_blob else None,
                        "music_asset_id": music_blob.asset.id if music_blob else None,
                        "stitch_mode": resolved_mode,
                        "crossfade_seconds": (
                            req.stitch.crossfade_seconds if len(clip_blobs) >= 2 else 0.0
                        ),
                    },
                )
            )
            _mark_stage("stitch", status="completed", asset_id=final_asset.id)
            stage_tracker["current_stage"] = "completed"
            return final_asset

        return self._jobs.enqueue(
            project_id=project_id,
            user_id=user_id,
            modality=Modality.PRODUCTION,
            provider="production_pipeline",
            model_id=primary_model_id,
            credit_cost=credit_cost,
            work_fn=_work,
            idempotency_key=idempotency_key,
            metadata=stage_tracker,
        )
