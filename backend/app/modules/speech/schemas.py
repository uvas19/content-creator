"""Pydantic API and domain schemas for the Text-to-Speech (Voiceover) module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_TTS_MODEL_ID = "eleven_multilingual_v2"
MAX_TTS_TEXT_CHARS = 5_000

TtsOutputFormat = Literal[
    "mp3_44100_128",
    "mp3_44100_192",
    "pcm_44100",
    "wav_44100",
    "opus_48000_128",
]


class VoiceDTO(BaseModel):
    """Voice descriptor exposed to the webapp Voiceover Studio picker."""

    voice_id: str
    name: str
    category: str = "premade"
    description: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    preview_url: str | None = None


class VoiceSettingsDTO(BaseModel):
    """Fine-grained ElevenLabs voice synthesis controls."""

    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)
    style: float = Field(default=0.0, ge=0.0, le=1.0)
    speed: float = Field(default=1.0, ge=0.7, le=1.2)
    use_speaker_boost: bool = True


class SynthesizeSpeechJobRequest(BaseModel):
    """Request payload for enqueueing an async voiceover synthesis job."""

    provider: str = "elevenlabs"
    model_id: str | None = None
    voice_id: str = Field(..., min_length=1, max_length=128)
    voice_name: str | None = Field(default=None, max_length=128)
    text: str = Field(..., min_length=1, max_length=MAX_TTS_TEXT_CHARS)
    language_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=10,
        description="Optional ISO-639-1 language code (e.g. 'en', 'es', 'ja').",
    )
    output_format: TtsOutputFormat = "mp3_44100_128"
    voice_settings: VoiceSettingsDTO = Field(default_factory=VoiceSettingsDTO)
    seed: int | None = Field(default=None, ge=0, le=4_294_967_295)
