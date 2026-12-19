"""Text-to-Speech orchestration service integrating providers, storage, assets, and jobs."""

from __future__ import annotations

import math
from uuid import uuid4

from app.core.assets import AssetKind, InMemoryAssetRepository, MediaAsset
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import GenerationJob, JobManager, Modality
from app.core.storage import StorageBackend
from app.modules.speech.providers.base import SpeechProvider
from app.modules.speech.schemas import (
    SpeechVoiceProfilesDTO,
    SynthesizeSpeechJobRequest,
    VoiceDTO,
    detect_script_language,
)


def estimate_speech_credits(text: str) -> int:
    """Estimate credit cost (~1 credit per 200 characters, minimum 2 credits)."""
    return max(2, math.ceil(len(text.strip()) / 200))


class SpeechService:
    """Coordinates TTS providers, language voice profiles, storage, assets, and async jobs."""

    def __init__(
        self,
        *,
        providers: dict[str, SpeechProvider],
        storage: StorageBackend,
        assets: InMemoryAssetRepository,
        jobs: JobManager,
    ) -> None:
        self._providers = providers
        self._storage = storage
        self._assets = assets
        self._jobs = jobs

    def _get_provider(self, name: str) -> SpeechProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"Unknown speech provider '{name}'. Available: {sorted(self._providers)}.",
                http_status=400,
            )
        return provider

    def get_voice_profiles(self, *, provider_name: str = "elevenlabs") -> SpeechVoiceProfilesDTO:
        provider = self._get_provider(provider_name)
        return provider.get_voice_profiles()

    async def list_voices(self, *, provider_name: str = "elevenlabs") -> list[VoiceDTO]:
        provider = self._get_provider(provider_name)
        return await provider.list_voices()

    async def get_voice(self, voice_id: str, *, provider_name: str = "elevenlabs") -> VoiceDTO:
        provider = self._get_provider(provider_name)
        return await provider.get_voice(voice_id)

    def _resolve_voice_and_language(
        self,
        provider: SpeechProvider,
        req: SynthesizeSpeechJobRequest,
    ) -> tuple[str, str]:
        resolved_lang = (
            req.language_code.strip().lower()
            if req.language_code and req.language_code.strip()
            else detect_script_language(req.text)
        )
        if req.voice_id and req.voice_id.strip():
            return req.voice_id.strip(), resolved_lang

        profiles = provider.get_voice_profiles()
        fallback_voice = (
            profiles.configured_voices.get(resolved_lang)
            or profiles.recommended_voices.get(resolved_lang)
            or profiles.recommended_voices.get("en")
        )
        if not fallback_voice:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                f"No voice_id provided and no default voice profile configured for language '{resolved_lang}'.",
                http_status=400,
            )
        return fallback_voice, resolved_lang

    def enqueue_synthesize(
        self,
        *,
        project_id: str,
        user_id: str,
        req: SynthesizeSpeechJobRequest,
        idempotency_key: str | None = None,
    ) -> GenerationJob:
        provider = self._get_provider(req.provider)
        model_id = req.model_id or provider.default_model_id
        resolved_voice_id, resolved_language = self._resolve_voice_and_language(provider, req)
        credit_cost = estimate_speech_credits(req.text)

        async def _work() -> MediaAsset:
            result = await provider.synthesize(
                voice_id=resolved_voice_id,
                text=req.text,
                model_id=model_id,
                language_code=resolved_language,
                output_format=req.output_format,
                voice_settings=req.voice_settings,
                seed=req.seed,
            )
            asset_id = f"ast_{uuid4().hex[:12]}"
            key = f"projects/{project_id}/speech/{asset_id}.{result.file_extension}"
            stored = await self._storage.put_bytes(
                key,
                result.audio_bytes,
                content_type=result.mime_type,
            )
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
                prompt=req.text,
                metadata={
                    "audio_subtype": "voiceover",
                    "language": resolved_language,
                    "voice_id": resolved_voice_id,
                    "voice_name": req.voice_name,
                    "voice_settings": req.voice_settings.model_dump(),
                    "character_count": len(req.text),
                },
            )
            return self._assets.save(asset)

        return self._jobs.enqueue(
            project_id=project_id,
            user_id=user_id,
            modality=Modality.SPEECH,
            provider=provider.name,
            model_id=model_id,
            credit_cost=credit_cost,
            work_fn=_work,
            idempotency_key=idempotency_key,
        )
