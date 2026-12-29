"""Pydantic schemas for the Video Studio module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GenerateVideoJobRequest(BaseModel):
    """Request payload for enqueueing an async video generation job."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "provider": "veo",
                "model_id": "gemini-omni-1.2-flash",
                "prompt": "Slow dolly-in across a sunlit creator studio desk as dust motes drift through warm window light",
                "aspect_ratio": "16:9",
                "duration_seconds": 8,
                "reference_image_asset_id": "ast_9f31c0a2b4e1",
            }
        }
    )

    provider: str = "veo"
    model_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=4_000)
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    duration_seconds: int = Field(default=8, ge=3, le=16)
    reference_image_asset_id: str | None = Field(
        default=None,
        description="Optional MediaAsset ID from the Images module to animate (image-to-video).",
    )
