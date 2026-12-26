"""Pydantic API and domain schemas for the Text-to-Speech (Voiceover) module."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_TTS_MODEL_ID = "eleven_v4"
MAX_TTS_TEXT_CHARS = 100_000

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

SpeechLanguage = Literal["en", "hi"]

TtsOutputFormat = Literal[
    "mp3_44100_128",
    "mp3_44100_192",
    "pcm_44100",
    "wav_44100",
    "opus_48000_128",
]


def detect_script_language(text: str) -> SpeechLanguage:
    """Detect Hindi ('hi') when Devanagari characters are present, else English ('en')."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    return "en"


class VoiceDTO(BaseModel):
    """Voice descriptor exposed to the webapp Voiceover Studio picker."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "voice_id": "JBFqnCBsd6RMkjVDRZzb",
                "name": "George",
                "category": "premade",
                "description": "Warm, resonant British narrator for documentaries and product films.",
                "labels": {"accent": "British", "gender": "male", "use_case": "narration"},
                "preview_url": "https://storage.googleapis.com/eleven-public-prod/premade/voices/JBFqnCBsd6RMkjVDRZzb/preview.mp3",
                "pinned": True,
                "language": "en",
            }
        }
    )

    voice_id: str
    name: str
    category: str = "premade"
    description: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    preview_url: str | None = None
    pinned: bool = False
    language: str | None = None


class SpeechVoiceProfilesDTO(BaseModel):
    """Configured per-language default Voice IDs (e.g. 'en' and 'hi')."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "configured_voices": {
                    "en": "JBFqnCBsd6RMkjVDRZzb",
                    "hi": "pFZP5JQG7iQjIQuC4Bku",
                },
                "recommended_voices": {
                    "en": "JBFqnCBsd6RMkjVDRZzb",
                    "hi": "pFZP5JQG7iQjIQuC4Bku",
                },
            }
        }
    )

    configured_voices: dict[str, str] = Field(default_factory=dict)
    recommended_voices: dict[str, str] = Field(default_factory=dict)


class VoiceSettingsDTO(BaseModel):
    """Fine-grained ElevenLabs voice synthesis controls (supports both v4 and legacy v2)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "clone_strength": None,
                "style": 0.0,
                "speed": 1.0,
                "use_speaker_boost": True,
            }
        }
    )

    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)
    clone_strength: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Eleven v4 Professional Voice Clone adherence (0.0-1.0; recommended 0.0 default).",
    )
    # Legacy v2 controls (ignored/omitted automatically on Eleven v4 / v4 Turbo)
    style: float = Field(default=0.0, ge=0.0, le=1.0)
    speed: float = Field(default=1.0, ge=0.7, le=1.2)
    use_speaker_boost: bool = True


class SynthesizeSpeechJobRequest(BaseModel):
    """Request payload for enqueueing an async voiceover synthesis job."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "provider": "elevenlabs",
                "model_id": "eleven_v4",
                "voice_id": "JBFqnCBsd6RMkjVDRZzb",
                "voice_name": "George",
                "text": "[warm, measured] Every great video starts with a clear story. [soft pause] Here is how we built ours.",
                "language_code": "en",
                "output_format": "mp3_44100_128",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                },
            }
        }
    )

    provider: str = "elevenlabs"
    model_id: str | None = None
    voice_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Explicit ElevenLabs voice_id, or omit to use the configured language voice profile.",
    )
    voice_name: str | None = Field(default=None, max_length=128)
    text: str = Field(..., min_length=1, max_length=MAX_TTS_TEXT_CHARS)
    language_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=10,
        description="Optional ISO-639-1/639-3 language code (e.g. 'en', 'hi').",
    )
    output_format: TtsOutputFormat = "mp3_44100_128"
    voice_settings: VoiceSettingsDTO = Field(default_factory=VoiceSettingsDTO)
    seed: int | None = Field(default=None, ge=0, le=4_294_967_295)
