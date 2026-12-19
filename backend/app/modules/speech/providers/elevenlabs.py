"""Async ElevenLabs Text-to-Speech provider adapter."""

from __future__ import annotations

import time
from typing import Any

from elevenlabs import AsyncElevenLabs, VoiceSettings
from elevenlabs.core.api_error import ApiError

from app.core.errors import ErrorCode, GenerationError
from app.modules.speech.providers.base import SynthesizedSpeechResult
from app.modules.speech.schemas import (
    DEFAULT_TTS_MODEL_ID,
    VoiceDTO,
    VoiceSettingsDTO,
)

# Curated premade ElevenLabs voices returned immediately when no API key is set locally,
# so the Voiceover Studio UI renders realistic voice options out of the box.
DEFAULT_PREMADE_VOICES: list[VoiceDTO] = [
    VoiceDTO(
        voice_id="JBFqnCBsd6RMkjVDRZzb",
        name="George",
        category="premade",
        description="Warm, captivating British narrator suited for documentaries and product stories.",
        labels={"accent": "british", "gender": "male", "use_case": "narration"},
    ),
    VoiceDTO(
        voice_id="EXAVITQu4vr4xnSDxMaL",
        name="Sarah",
        category="premade",
        description="Clear, reassuring American voice ideal for explainers and tutorials.",
        labels={"accent": "american", "gender": "female", "use_case": "explainer"},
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

    if exc.status_code in {400, 404, 422}:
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
        timeout_seconds: float = 120.0,
        voices_cache_ttl_seconds: float = 300.0,
        client: AsyncElevenLabs | None = None,
    ) -> None:
        self.default_model_id = default_model_id
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._voices_cache_ttl = voices_cache_ttl_seconds
        self._client = client
        self._cached_voices: tuple[float, list[VoiceDTO]] | None = None

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self._api_key)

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
        self._client = AsyncElevenLabs(api_key=self._api_key, timeout=self._timeout_seconds)
        return self._client

    async def list_voices(self) -> list[VoiceDTO]:
        if not self.is_configured:
            return list(DEFAULT_PREMADE_VOICES)

        now = time.monotonic()
        if self._cached_voices is not None:
            expires_at, voices = self._cached_voices
            if now < expires_at:
                return list(voices)

        client = self._get_client()
        try:
            response = await client.voices.get_all()
        except ApiError as exc:
            raise _map_tts_api_error(exc) from exc

        voices: list[VoiceDTO] = []
        for raw in getattr(response, "voices", None) or []:
            raw_labels = getattr(raw, "labels", None) or {}
            labels = {str(k): str(v) for k, v in dict(raw_labels).items() if v is not None}
            voices.append(
                VoiceDTO(
                    voice_id=getattr(raw, "voice_id", ""),
                    name=getattr(raw, "name", "Unnamed Voice"),
                    category=str(getattr(raw, "category", None) or "premade"),
                    description=getattr(raw, "description", None),
                    labels=labels,
                    preview_url=getattr(raw, "preview_url", None),
                )
            )

        resolved = voices or list(DEFAULT_PREMADE_VOICES)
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
            "voice_settings": VoiceSettings(
                stability=settings_dto.stability,
                similarity_boost=settings_dto.similarity_boost,
                style=settings_dto.style,
                speed=settings_dto.speed,
                use_speaker_boost=settings_dto.use_speaker_boost,
            ),
        }
        if language_code is not None:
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
        return SynthesizedSpeechResult(
            audio_bytes=b"".join(chunks),
            mime_type=mime_type,
            file_extension=ext,
            model_id=resolved_model,
            provider_ref_id=request_id,
            duration_ms=_estimate_speech_duration_ms(text, speed=settings_dto.speed),
        )
