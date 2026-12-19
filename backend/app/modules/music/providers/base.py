"""Provider protocol for pluggable music generation backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.modules.music.schemas import CompositionPlanDTO


@dataclass(frozen=True)
class ComposedAudioResult:
    audio_bytes: bytes
    mime_type: str
    file_extension: str
    model_id: str
    provider_ref_id: str | None = None
    duration_ms: int | None = None


class MusicProvider(Protocol):
    """Abstract interface implemented by ElevenLabs (and any future music provider)."""

    name: str
    default_model_id: str

    @property
    def is_configured(self) -> bool: ...

    async def create_plan(
        self,
        *,
        prompt: str,
        duration_ms: int | None = None,
        source_plan: CompositionPlanDTO | None = None,
        model_id: str | None = None,
    ) -> CompositionPlanDTO: ...

    async def compose(
        self,
        *,
        prompt: str | None = None,
        composition_plan: CompositionPlanDTO | None = None,
        duration_ms: int | None = None,
        force_instrumental: bool = True,
        output_format: str = "auto",
        seed: int | None = None,
        sign_with_c2pa: bool = False,
        model_id: str | None = None,
    ) -> ComposedAudioResult: ...
