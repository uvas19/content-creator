"""Pydantic schemas for the Image Studio module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AspectRatio = Literal["1:1", "16:9", "9:16", "4:3", "3:4"]


class GenerateImageJobRequest(BaseModel):
    """Request payload for enqueueing an async image generation job."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "provider": "nano_banana",
                "model_id": "gemini-2.5-flash-image",
                "prompt": "Editorial studio still-life of a brushed brass microphone on warm walnut wood, soft key light, 35mm film grain",
                "aspect_ratio": "16:9",
                "quality": "high",
            }
        }
    )

    provider: Literal["nano_banana", "openai"] = Field(
        default="nano_banana",
        description="Image provider: `nano_banana` (Google Gemini Image) or `openai` (ChatGPT `gpt-image-1`).",
    )
    model_id: str | None = Field(default=None, description="Optional model override.")
    prompt: str = Field(..., min_length=1, max_length=4_000)
    aspect_ratio: AspectRatio = "16:9"
    quality: Literal["standard", "high"] = "standard"
