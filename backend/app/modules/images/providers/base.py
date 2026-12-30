"""Provider protocol for pluggable image generation backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ImageReferenceInput:
    image_bytes: bytes
    mime_type: str


@dataclass(frozen=True)
class GeneratedImageResult:
    image_bytes: bytes
    mime_type: str
    file_extension: str
    model_id: str
    width: int | None = None
    height: int | None = None
    provider_ref_id: str | None = None


class ImageProvider(Protocol):
    """Abstract interface implemented by Nano Banana (Gemini), OpenAI, etc."""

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
        quality: str = "standard",
        model_id: str | None = None,
        reference_image: ImageReferenceInput | None = None,
    ) -> GeneratedImageResult: ...
