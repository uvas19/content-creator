"""Unified model catalog exposed to webapp screens so UI controls stay data-driven."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelDescriptor(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "modality": "speech",
                "provider": "elevenlabs",
                "model_id": "eleven_v4",
                "display_name": "ElevenLabs Eleven v4 (TTS)",
                "configured": True,
                "credit_cost": 2,
                "capabilities": {
                    "models": ["eleven_v4", "eleven_v4_turbo", "eleven_multilingual_v2"],
                    "max_characters": 100000,
                    "audio_tags": True,
                    "clone_strength": True,
                    "supported_languages_count": 90,
                },
            }
        }
    )

    modality: str = Field(..., description="Generation modality: speech, music, image, or video.")
    provider: str = Field(..., description="Provider identifier, e.g. elevenlabs, nano_banana, openai, veo.")
    model_id: str = Field(..., description="Default upstream model ID used by this provider.")
    display_name: str = Field(..., description="Human-readable label rendered in webapp pickers.")
    configured: bool = Field(..., description="True when the required API key is configured on the backend.")
    credit_cost: int = Field(..., description="Baseline credit cost per generation unit.")
    capabilities: dict[str, Any] = Field(
        default_factory=dict,
        description="Supported aspect ratios, durations, audio formats, and feature flags.",
    )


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
