"""Centralized configuration for the multi-module Content Creator backend."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Content Creator Backend API"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    # Storage (local filesystem by default; swap StorageBackend for S3/GCS/R2 in prod)
    storage_dir: Path = Path("data/storage")

    # Credits & per-modality concurrency caps
    default_user_credits: int = 1000
    max_concurrent_image_jobs: int = 4
    max_concurrent_music_jobs: int = 2
    max_concurrent_speech_jobs: int = 4
    max_concurrent_video_jobs: int = 1

    # Music & Speech — ElevenLabs (Music v2.5 + Eleven v4 TTS + 1:1 Proxy)
    elevenlabs_api_key: str | None = None
    elevenlabs_base_url: str = "https://api.elevenlabs.io"
    elevenlabs_music_model: str = "music_v2_5"
    elevenlabs_tts_model: str = "eleven_v4"
    elevenlabs_voice_id_en: str | None = None
    elevenlabs_voice_id_hi: str | None = None
    elevenlabs_timeout_seconds: float = 180.0

    # Images — Nano Banana (Google Gemini) & OpenAI
    gemini_api_key: str | None = None
    nano_banana_model: str = "gemini-2.5-flash-image"
    openai_api_key: str | None = None
    openai_image_model: str = "gpt-image-1"

    # Video — Google Gemini Omni 1.2 Flash (/v1beta/interactions)
    veo_model: str = "gemini-omni-1.2-flash"
    veo_poll_interval_seconds: float = 5.0
    veo_max_poll_seconds: float = 600.0
    veo_timeout_seconds: float = 600.0

    provider_timeout_seconds: float = 120.0

    # Request/Response & Outbound Provider Telemetry Logging
    log_api_requests: bool = False
    log_outbound_providers: bool = True
