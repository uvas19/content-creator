"""Unified model catalog exposed to webapp screens so UI controls stay data-driven."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ModelDescriptor(BaseModel):
    modality: str  # "music" | "image" | "video"
    provider: str  # e.g. "elevenlabs", "nano_banana", "openai", "veo"
    model_id: str
    display_name: str
    configured: bool
    credit_cost: int
    capabilities: dict[str, Any] = Field(default_factory=dict)


class ModelCatalog:
    """Registry of available generation models across all modalities."""

    def __init__(self) -> None:
        self._models: list[ModelDescriptor] = []

    def register(self, descriptor: ModelDescriptor) -> None:
        self._models.append(descriptor)

    def list(self, *, modality: str | None = None) -> list[ModelDescriptor]:
        if modality is None:
            return list(self._models)
        return [m for m in self._models if m.modality == modality]
