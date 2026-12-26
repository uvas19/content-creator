"""Pydantic API and domain schemas for the music module (SDK-independent)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_MUSIC_MODEL_ID = "music_v2_5"
MIN_CHUNK_DURATION_MS = 3_000
MAX_CHUNK_DURATION_MS = 120_000
MIN_TOTAL_DURATION_MS = 3_000
MAX_TOTAL_DURATION_MS = 600_000
MAX_CHUNKS = 30
MAX_STYLES_PER_CHUNK = 50
MAX_PROMPT_CHARS = 4_100


class CompositionChunkDTO(BaseModel):
    """Single timed section inside a structured music composition plan."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "[Intro] Warm analog synth pad with subtle vinyl crackle",
                "duration_ms": 10000,
                "positive_styles": ["lofi hip-hop", "warm rhodes", "80 bpm", "instrumental"],
                "negative_styles": ["vocals", "heavy distortion"],
                "context_adherence": "high",
            }
        }
    )

    text: str = Field(..., min_length=1, description="Section header (e.g. [Intro]) and optional lyrics/cues.")
    duration_ms: int = Field(..., ge=MIN_CHUNK_DURATION_MS, le=MAX_CHUNK_DURATION_MS)
    positive_styles: list[str] = Field(..., min_length=1, max_length=MAX_STYLES_PER_CHUNK)
    negative_styles: list[str] = Field(default_factory=list, max_length=MAX_STYLES_PER_CHUNK)
    context_adherence: Literal["low", "medium", "high"] = "high"


class CompositionPlanDTO(BaseModel):
    """Provider-agnostic structured composition plan exchanged with the webapp."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "chunks": [
                    {
                        "text": "[Intro] Warm analog synth pad and soft rimshot",
                        "duration_ms": 8000,
                        "positive_styles": ["chillhop", "warm electric piano", "82 bpm"],
                        "negative_styles": ["vocals", "harsh cymbals"],
                        "context_adherence": "high",
                    },
                    {
                        "text": "[Main Groove] Dusty boom-bap groove suitable under spoken narration",
                        "duration_ms": 22000,
                        "positive_styles": ["chillhop", "upright bass", "soft snare", "82 bpm"],
                        "negative_styles": ["vocals", "lead solo"],
                        "context_adherence": "high",
                    },
                ]
            }
        }
    )

    chunks: list[CompositionChunkDTO] = Field(..., min_length=1, max_length=MAX_CHUNKS)

    @property
    def total_duration_ms(self) -> int:
        return sum(chunk.duration_ms for chunk in self.chunks)

    @model_validator(mode="after")
    def _validate_total_duration(self) -> "CompositionPlanDTO":
        total = self.total_duration_ms
        if not (MIN_TOTAL_DURATION_MS <= total <= MAX_TOTAL_DURATION_MS):
            raise ValueError(
                f"Total plan duration {total} ms must be between "
                f"{MIN_TOTAL_DURATION_MS} and {MAX_TOTAL_DURATION_MS} ms."
            )
        return self


class CreateMusicPlanRequest(BaseModel):
    """Request payload for drafting a free (0-credit) structured composition plan."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prompt": "Upbeat minimalist tech product launch background music with clean marimba plucks and warm sub-bass, voiceover-friendly midrange",
                "duration_ms": 30000,
                "provider": "elevenlabs",
                "model_id": "music_v2_5",
            }
        }
    )

    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    duration_ms: int | None = Field(default=None, ge=MIN_TOTAL_DURATION_MS, le=MAX_TOTAL_DURATION_MS)
    source_plan: CompositionPlanDTO | None = None
    provider: str = "elevenlabs"
    model_id: str | None = None


class ComposeMusicJobRequest(BaseModel):
    """Request payload for enqueueing an async background music generation job."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "provider": "elevenlabs",
                "model_id": "music_v2_5",
                "prompt": "Warm lo-fi chillhop beat with rhodes chords and soft vinyl texture for a vlog background",
                "duration_ms": 30000,
                "force_instrumental": True,
                "output_format": "mp3_48000_192",
            }
        }
    )

    provider: str = "elevenlabs"
    model_id: str | None = None
    prompt: str | None = Field(default=None, min_length=1, max_length=MAX_PROMPT_CHARS)
    composition_plan: CompositionPlanDTO | None = None
    duration_ms: int | None = Field(default=None, ge=MIN_TOTAL_DURATION_MS, le=MAX_TOTAL_DURATION_MS)
    force_instrumental: bool = True
    output_format: str = "auto"
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    sign_with_c2pa: bool = False

    @model_validator(mode="after")
    def _validate_source(self) -> "ComposeMusicJobRequest":
        has_prompt = self.prompt is not None and bool(self.prompt.strip())
        has_plan = self.composition_plan is not None
        if has_prompt == has_plan:
            raise ValueError("Provide exactly one of 'prompt' or 'composition_plan'.")
        if has_plan and self.duration_ms is not None:
            raise ValueError("'duration_ms' cannot be set when using 'composition_plan'; set chunk durations instead.")
        if has_prompt and self.seed is not None:
            raise ValueError("'seed' is only supported with 'composition_plan', not 'prompt'.")
        return self


class MusicPresetDTO(BaseModel):
    """Starter composition plan served to the webapp Music Studio screen."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "vlog_chillhop",
                "name": "Creator Vlog Chillhop",
                "description": "Warm Rhodes chords and laid-back percussion carved out for clear voiceovers.",
                "total_duration_ms": 30000,
                "plan": {
                    "chunks": [
                        {
                            "text": "[Intro] Warm analog Rhodes chords",
                            "duration_ms": 10000,
                            "positive_styles": ["lofi chillhop", "warm rhodes", "82 bpm"],
                            "negative_styles": ["vocals"],
                            "context_adherence": "high",
                        },
                        {
                            "text": "[Groove] Laid-back drum loop under narration",
                            "duration_ms": 20000,
                            "positive_styles": ["lofi chillhop", "soft boom-bap", "82 bpm"],
                            "negative_styles": ["vocals"],
                            "context_adherence": "high",
                        },
                    ]
                },
            }
        }
    )

    id: str
    name: str
    description: str
    total_duration_ms: int
    plan: CompositionPlanDTO
