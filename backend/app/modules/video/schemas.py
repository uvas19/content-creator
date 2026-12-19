"""Pydantic schemas for the Video Studio module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GenerateVideoJobRequest(BaseModel):
    """Request payload for enqueueing an async video generation job."""

    provider: str = "veo"
    model_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=4_000)
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    duration_seconds: int = Field(default=8, ge=4, le=16)
    reference_image_asset_id: str | None = Field(
        default=None,
        description="Optional MediaAsset ID from the Images module to animate (image-to-video).",
    )
