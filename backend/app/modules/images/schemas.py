"""Pydantic schemas for the Image Studio module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AspectRatio = Literal["1:1", "16:9", "9:16", "4:3", "3:4"]


class GenerateImageJobRequest(BaseModel):
    """Request payload for enqueueing an async image generation job."""

    provider: Literal["nano_banana", "openai"] = "nano_banana"
    model_id: str | None = None
    prompt: str = Field(..., min_length=1, max_length=4_000)
    aspect_ratio: AspectRatio = "16:9"
    quality: Literal["standard", "high"] = "standard"
