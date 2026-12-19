"""Provider protocol for pluggable Text-to-Speech backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.modules.speech.schemas import SpeechVoiceProfilesDTO, VoiceDTO, VoiceSettingsDTO


@dataclass(frozen=True)
class SynthesizedSpeechResult:
    audio_bytes: bytes
    mime_type: str
    file_extension: str
    model_id: str
    provider_ref_id: str | None = None
    duration_ms: int | None = None


class SpeechProvider(Protocol):
    """Abstract interface implemented by ElevenLabs TTS (and any future speech provider)."""

    name: str
    default_model_id: str

    @property
    def is_configured(self) -> bool: ...

    def get_voice_profiles(self) -> SpeechVoiceProfilesDTO: ...

    async def list_voices(self) -> list[VoiceDTO]: ...

    async def get_voice(self, voice_id: str) -> VoiceDTO: ...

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
    ) -> SynthesizedSpeechResult: ...
