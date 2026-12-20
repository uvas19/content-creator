"""Async ElevenLabs Text-to-Speech provider adapter with EN/HI language voice profiles."""

from __future__ import annotations

import time
from typing import Any

from elevenlabs import AsyncElevenLabs, VoiceSettings
from elevenlabs.core.api_error import ApiError

from app.core.errors import ErrorCode, GenerationError
from app.modules.speech.providers.base import SynthesizedSpeechResult
from app.modules.speech.schemas import (
    DEFAULT_TTS_MODEL_ID,
    SpeechVoiceProfilesDTO,
    VoiceDTO,
    VoiceSettingsDTO,
)

DEFAULT_STARTER_VOICE_EN = "JBFqnCBsd6RMkjVDRZzb"
DEFAULT_STARTER_VOICE_HI = "EXAVITQu4vr4xnSDxMaL"

# Curated premade ElevenLabs voices returned immediately when no API key is set locally,
# so the Voiceover Studio UI renders realistic voice options out of the box.
DEFAULT_PREMADE_VOICES: list[VoiceDTO] = [
    VoiceDTO(
        voice_id=DEFAULT_STARTER_VOICE_EN,
        name="George",
        category="premade",
        description="Warm, captivating narrator suited for English documentaries and product stories.",
        labels={"accent": "british", "gender": "male", "use_case": "narration"},
        language="en",
    ),
    VoiceDTO(
        voice_id=DEFAULT_STARTER_VOICE_HI,
        name="Sarah (Multilingual)",
        category="premade",
        description="Clear, expressive multilingual voice supporting Hindi and English with native accent handling on Eleven v4.",
        labels={"language": "hindi + english", "gender": "female", "use_case": "explainer"},
        language="hi",
    ),
    VoiceDTO(
        voice_id="TX3LPaxmHKxFdv7VOQHJ",
        name="Liam",
        category="premade",
        description="Energetic, modern creator voice for YouTube intros and social reels.",
        labels={"accent": "american", "gender": "male", "use_case": "social_media"},
    ),
    VoiceDTO(
        voice_id="Xb7hH8MSUJpSbSDYk0k2",
        name="Alice",
        category="premade",
        description="Confident, articulate voiceover tone for brand films and announcements.",
        labels={"accent": "british", "gender": "female", "use_case": "editorial"},
    ),
]


def _is_v4_model(model_id: str) -> bool:
    """Return True for Eleven v4 and Eleven v4 Turbo (`eleven_v4`, `eleven_v4_turbo`)."""
    return model_id.strip().lower().startswith("eleven_v4")


def _build_sdk_voice_settings(model_id: str, dto: VoiceSettingsDTO) -> VoiceSettings:
    """Construct model-compatible ElevenLabs VoiceSettings.

    Per ElevenLabs v4 docs, `eleven_v4` and `eleven_v4_turbo` use `stability`,
    `similarity_boost`, and optional `clone_strength` (for PVCs); `style` and `speed`
    are not available on Eleven v4.
    """
    if _is_v4_model(model_id):
        v4_kwargs: dict[str, Any] = {
            "stability": dto.stability,
            "similarity_boost": dto.similarity_boost,
        }
        if dto.clone_strength is not None:
            v4_kwargs["clone_strength"] = dto.clone_strength
        return VoiceSettings(**v4_kwargs)

    return VoiceSettings(
        stability=dto.stability,
        similarity_boost=dto.similarity_boost,
        style=dto.style,
        speed=dto.speed,
        use_speaker_boost=dto.use_speaker_boost,
    )


def _supports_language_code_param(model_id: str) -> bool:
    """`eleven_v4`, `eleven_v4_turbo`, and `eleven_flash_v2_5` accept `language_code`; `multilingual_v2` rejects it."""
    normalized = model_id.strip().lower()
    if normalized in {"eleven_multilingual_v2", "eleven_multilingual_v1", "eleven_monolingual_v1"}:
        return False
    return True


def _estimate_speech_duration_ms(text: str, speed: float = 1.0) -> int:
    """Approximate spoken duration (~150 words per minute adjusted for speed)."""
    words = max(1, len(text.split()))
    effective_wpm = 150.0 * max(0.7, min(1.2, speed))
    return max(1_000, int(round((words / effective_wpm) * 60_000)))


def _infer_format_meta(output_format: str, header_content_type: str) -> tuple[str, str]:
    fmt = output_format.lower()
    if fmt.startswith("wav_"):
        return "audio/wav", "wav"
    if fmt.startswith("pcm_"):
        return "audio/pcm", "pcm"
    if fmt.startswith("opus_"):
        return "audio/ogg", "opus"
    return (header_content_type or "audio/mpeg"), "mp3"


def _raw_voice_to_dto(
    raw: Any,
    *,
    pinned: bool = False,
    language: str | None = None,
) -> VoiceDTO:
    raw_labels = getattr(raw, "labels", None) or {}
    labels = {str(k): str(v) for k, v in dict(raw_labels).items() if v is not None}
    return VoiceDTO(
        voice_id=getattr(raw, "voice_id", ""),
        name=getattr(raw, "name", "Unnamed Voice"),
        category=str(getattr(raw, "category", None) or "premade"),
        description=getattr(raw, "description", None),
        labels=labels,
        preview_url=getattr(raw, "preview_url", None),
        pinned=pinned,
        language=language,
    )


def _map_tts_api_error(exc: ApiError) -> GenerationError:
    body = exc.body if isinstance(exc.body, dict) else {}
    detail = body.get("detail")
    status_str = detail.get("status") if isinstance(detail, dict) else None
    msg = (
        detail.get("message")
        if isinstance(detail, dict)
        else (detail if isinstance(detail, str) else None)
    ) or str(exc)

    if exc.status_code == 429 or status_str == "too_many_concurrent_requests":
        return GenerationError(
            ErrorCode.RATE_LIMITED,
            "ElevenLabs TTS rate or concurrency limit reached. Please retry shortly.",
            http_status=429,
            retryable=True,
            provider="elevenlabs",
        )

    if status_str in {"quota_exceeded", "insufficient_balance"}:
        return GenerationError(
            ErrorCode.INSUFFICIENT_CREDITS,
            f"ElevenLabs account quota exceeded: {msg}",
            http_status=402,
            retryable=False,
            provider="elevenlabs",
        )

    if exc.status_code == 404:
        return GenerationError(
            ErrorCode.NOT_FOUND,
            f"ElevenLabs voice not found: {msg}",
            http_status=404,
            retryable=False,
            provider="elevenlabs",
        )

    if exc.status_code in {400, 422}:
        return GenerationError(
            ErrorCode.VALIDATION_ERROR,
            msg,
            http_status=exc.status_code,
            retryable=False,
            provider="elevenlabs",
        )

    is_upstream = exc.status_code is not None and exc.status_code >= 500
    return GenerationError(
        ErrorCode.PROVIDER_ERROR,
        msg,
        http_status=502 if is_upstream else (exc.status_code or 502),
        retryable=is_upstream,
        provider="elevenlabs",
    )


class ElevenLabsSpeechProvider:
    """Async adapter implementing SpeechProvider against ElevenLabs Text-to-Speech."""

    name = "elevenlabs"

    def __init__(
        self,
        *,
        api_key: str | None,
        default_model_id: str = DEFAULT_TTS_MODEL_ID,
        pinned_voice_ids: dict[str, str] | None = None,
        timeout_seconds: float = 120.0,
        voices_cache_ttl_seconds: float = 300.0,
        client: AsyncElevenLabs | None = None,
        httpx_client: Any = None,
    ) -> None:
        self.default_model_id = default_model_id
        self._api_key = api_key
        self._pinned_voice_ids: dict[str, str] = {
            lang.lower(): vid.strip()
            for lang, vid in (pinned_voice_ids or {}).items()
            if vid and vid.strip()
        }
        self._timeout_seconds = timeout_seconds
        self._voices_cache_ttl = voices_cache_ttl_seconds
        self._client = client
        self._httpx_client = httpx_client
        self._cached_voices: tuple[float, list[VoiceDTO]] | None = None
        self._single_voice_cache: dict[str, VoiceDTO] = {}

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self._api_key)

    def get_voice_profiles(self) -> SpeechVoiceProfilesDTO:
        recommended = {
            "en": self._pinned_voice_ids.get("en", DEFAULT_STARTER_VOICE_EN),
            "hi": self._pinned_voice_ids.get("hi", DEFAULT_STARTER_VOICE_HI),
        }
        return SpeechVoiceProfilesDTO(
            configured_voices=dict(self._pinned_voice_ids),
            recommended_voices=recommended,
        )

    def _get_client(self) -> AsyncElevenLabs:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "ElevenLabs API key is not configured on the backend (set ELEVENLABS_API_KEY).",
                http_status=503,
                provider=self.name,
            )
        self._client = AsyncElevenLabs(
            api_key=self._api_key,
            timeout=self._timeout_seconds,
            httpx_client=self._httpx_client,
        )
        return self._client

    def _pinned_lang_for_voice(self, voice_id: str) -> str | None:
        for lang, pinned_id in self._pinned_voice_ids.items():
            if pinned_id == voice_id:
                return lang
        return None

    async def get_voice(self, voice_id: str) -> VoiceDTO:
        cleaned = voice_id.strip()
        if not cleaned:
            raise GenerationError(
                ErrorCode.VALIDATION_ERROR,
                "voice_id must not be empty.",
                http_status=400,
                provider=self.name,
            )

        pinned_lang = self._pinned_lang_for_voice(cleaned)

        if not self.is_configured:
            for starter in DEFAULT_PREMADE_VOICES:
                if starter.voice_id == cleaned:
                    return starter.model_copy(
                        update={
                            "pinned": pinned_lang is not None or starter.pinned,
                            "language": pinned_lang or starter.language,
                        }
                    )
            short_id = cleaned[:8]
            label_lang = f" ({pinned_lang.upper()})" if pinned_lang else ""
            return VoiceDTO(
                voice_id=cleaned,
                name=f"Custom Voice {short_id}{label_lang}",
                category="custom",
                description="Custom ElevenLabs Voice ID (set ELEVENLABS_API_KEY in backend/.env to fetch live preview).",
                labels={"source": "custom_id"},
                pinned=pinned_lang is not None,
                language=pinned_lang,
            )

        if cleaned in self._single_voice_cache:
            return self._single_voice_cache[cleaned]

        client = self._get_client()
        try:
            raw = await client.voices.get(cleaned)
        except ApiError as exc:
            raise _map_tts_api_error(exc) from exc

        dto = _raw_voice_to_dto(
            raw,
            pinned=pinned_lang is not None,
            language=pinned_lang,
        )
        self._single_voice_cache[cleaned] = dto
        return dto

    async def list_voices(self) -> list[VoiceDTO]:
        if not self.is_configured:
            by_id = {v.voice_id: v.model_copy() for v in DEFAULT_PREMADE_VOICES}
            pinned_list: list[VoiceDTO] = []
            for lang, vid in self._pinned_voice_ids.items():
                if vid in by_id:
                    existing = by_id.pop(vid)
                    pinned_list.append(
                        existing.model_copy(update={"pinned": True, "language": lang})
                    )
                else:
                    pinned_list.append(await self.get_voice(vid))
            return pinned_list + list(by_id.values())

        now = time.monotonic()
        if self._cached_voices is not None:
            expires_at, cached = self._cached_voices
            if now < expires_at:
                return list(cached)

        client = self._get_client()
        try:
            response = await client.voices.get_all()
        except ApiError as exc:
            raise _map_tts_api_error(exc) from exc

        account_by_id: dict[str, VoiceDTO] = {}
        for raw in getattr(response, "voices", None) or []:
            dto = _raw_voice_to_dto(raw)
            if dto.voice_id:
                account_by_id[dto.voice_id] = dto

        # 1. Resolve pinned EN/HI voices first (even if they are shared library voices not in get_all)
        pinned_voices: list[VoiceDTO] = []
        for lang, vid in self._pinned_voice_ids.items():
            if vid in account_by_id:
                dto = account_by_id.pop(vid).model_copy(
                    update={"pinned": True, "language": lang}
                )
                pinned_voices.append(dto)
            else:
                try:
                    dto = await self.get_voice(vid)
                    pinned_voices.append(
                        dto.model_copy(update={"pinned": True, "language": lang})
                    )
                except GenerationError:
                    pinned_voices.append(
                        VoiceDTO(
                            voice_id=vid,
                            name=f"Pinned {lang.upper()} Voice ({vid[:8]})",
                            category="custom",
                            labels={"language": lang},
                            pinned=True,
                            language=lang,
                        )
                    )

        # 2. Sort remaining voices so user's cloned/custom/professional voices appear ahead of premade
        remaining = list(account_by_id.values())
        remaining.sort(key=lambda v: (v.category == "premade", v.name.lower()))

        resolved = pinned_voices + (remaining if (remaining or pinned_voices) else list(DEFAULT_PREMADE_VOICES))
        self._cached_voices = (now + self._voices_cache_ttl, resolved)
        return list(resolved)

    async def synthesize(
        self,
        *,
        voice_id: str,
        text: str,
        model_id: str | None = None,
        language_code: str | None = None,
        output_format: str = "mp3_44100_128",
        voice_settings: VoiceSettingsDTO | None = None,
        seed: int | None = None,
    ) -> SynthesizedSpeechResult:
        client = self._get_client()
        resolved_model = model_id or self.default_model_id
        settings_dto = voice_settings or VoiceSettingsDTO()

        kwargs: dict[str, Any] = {
            "text": text,
            "model_id": resolved_model,
            "output_format": output_format,
            "voice_settings": _build_sdk_voice_settings(resolved_model, settings_dto),
        }
        # Forward language_code on models that support it (eleven_v4, eleven_v4_turbo, eleven_flash_v2_5);
        # eleven_multilingual_v2 rejects language_code with HTTP 400.
        if language_code is not None and _supports_language_code_param(resolved_model):
            kwargs["language_code"] = language_code
        if seed is not None:
            kwargs["seed"] = seed

        try:
            async with client.text_to_speech.with_raw_response.convert(
                voice_id,
                **kwargs,
            ) as response:
                request_id = (
                    response.headers.get("request-id")
                    or response.headers.get("history-item-id")
                )
                header_ct = response.headers.get("content-type", "audio/mpeg").split(";")[0].strip()
                chunks: list[bytes] = []
                async for chunk in response.data:
                    if chunk:
                        chunks.append(chunk)
        except ApiError as exc:
            raise _map_tts_api_error(exc) from exc

        mime_type, ext = _infer_format_meta(output_format, header_ct)
        effective_speed = 1.0 if _is_v4_model(resolved_model) else settings_dto.speed
        return SynthesizedSpeechResult(
            audio_bytes=b"".join(chunks),
            mime_type=mime_type,
            file_extension=ext,
            model_id=resolved_model,
            provider_ref_id=request_id,
            duration_ms=_estimate_speech_duration_ms(text, speed=effective_speed),
        )
