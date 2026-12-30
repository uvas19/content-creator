"""Provider protocol for pluggable video generation backends (Veo, etc.)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ReferenceImageInput:
    image_bytes: bytes
    mime_type: str


@dataclass(frozen=True)
class GeneratedVideoResult:
    video_bytes: bytes
    mime_type: str
    file_extension: str
    model_id: str
    duration_ms: int | None = None
    provider_ref_id: str | None = None


class VideoProvider(Protocol):
    """Abstract interface implemented by Google Veo and any additional video model."""

    name: str
    default_model_id: str
    credit_cost: int

    @property
    def is_configured(self) -> bool: ...

    async def generate(
        self,
        *,
        prompt: str,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
        reference_image: ReferenceImageInput | None = None,
        end_reference_image: ReferenceImageInput | None = None,
        resolution: str | None = None,
        model_id: str | None = None,
    ) -> GeneratedVideoResult: ...
