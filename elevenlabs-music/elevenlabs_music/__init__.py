"""Simple Python integration for the ElevenLabs Music API."""

from elevenlabs_music.client import (
    DEFAULT_MODEL_ID,
    MAX_CHUNK_DURATION_MS,
    MAX_CHUNKS,
    MAX_TOTAL_DURATION_MS,
    MIN_CHUNK_DURATION_MS,
    MIN_TOTAL_DURATION_MS,
    MusicCompositionError,
    SectionSpec,
    VideoMusicComposer,
    build_composition_plan,
    load_composition_plan,
    save_composition_plan,
    validate_composition_plan,
)

__all__ = [
    "DEFAULT_MODEL_ID",
    "MAX_CHUNK_DURATION_MS",
    "MAX_CHUNKS",
    "MAX_TOTAL_DURATION_MS",
    "MIN_CHUNK_DURATION_MS",
    "MIN_TOTAL_DURATION_MS",
    "MusicCompositionError",
    "SectionSpec",
    "VideoMusicComposer",
    "build_composition_plan",
    "load_composition_plan",
    "save_composition_plan",
    "validate_composition_plan",
]
