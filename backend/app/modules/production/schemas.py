"""Pydantic contracts for unified end-to-end video production jobs (matching scripts/sample_production.json)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.modules.music.schemas import CompositionPlanDTO
from app.modules.speech.schemas import TtsOutputFormat, VoiceSettingsDTO


class ProductionTtsSpec(BaseModel):
    """Optional Voiceover / Text-to-Speech track configuration."""

    enabled: bool = True
    provider: str = "elevenlabs"
    model_id: str | None = Field(default="eleven_v4")
    text: str | None = Field(default=None, max_length=100_000)
    language_code: str | None = Field(default=None, max_length=12)
    voice_id: str | None = None
    output_format: TtsOutputFormat = "mp3_44100_128"
    voice_settings: VoiceSettingsDTO = Field(default_factory=VoiceSettingsDTO)
    seed: int | None = Field(default=None, ge=0, le=4_294_967_295)
    existing_asset_id: str | None = Field(
        default=None,
        description="Optional existing audio MediaAsset ID in the project to use instead of synthesizing.",
    )

    @model_validator(mode="after")
    def _validate_source(self) -> ProductionTtsSpec:
        if self.enabled and not self.existing_asset_id and not (self.text and self.text.strip()):
            raise ValueError(
                "When tts.enabled is true, provide either a non-empty 'text' or 'existing_asset_id'."
            )
        return self


class ProductionMusicSpec(BaseModel):
    """Optional Background Music score configuration."""

    enabled: bool = True
    provider: str = "elevenlabs"
    model_id: str | None = Field(default="music_v2_5")
    prompt: str | None = Field(default=None, max_length=4000)
    composition_plan: CompositionPlanDTO | None = None
    duration_ms: int | None = Field(default=None, ge=3_000, le=600_000)
    force_instrumental: bool = True
    output_format: str = "auto"
    seed: int | None = None
    start_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=600.0,
        description="Seconds into the final video at which the background music begins playing.",
    )
    duration_seconds: float | None = Field(
        default=None,
        ge=1.0,
        le=600.0,
        description=(
            "How long the background music plays (looped/trimmed, faded out at the end). "
            "When omitted, music spans from start_seconds to the end of the final video."
        ),
    )
    existing_asset_id: str | None = Field(
        default=None,
        description="Optional existing audio MediaAsset ID in the project to use instead of composing.",
    )

    @model_validator(mode="after")
    def _validate_source(self) -> ProductionMusicSpec:
        if (
            self.enabled
            and not self.existing_asset_id
            and self.composition_plan is None
            and not (self.prompt and self.prompt.strip())
        ):
            raise ValueError(
                "When music.enabled is true, provide 'prompt', 'composition_plan', or 'existing_asset_id'."
            )
        return self


class ProductionImageStepSpec(BaseModel):
    """Single keyframe image step exposed to video clips as `@image:<id>` and `@image:<1..N>`."""

    id: str | None = Field(
        default=None,
        max_length=64,
        description="Symbolic handle (e.g. 'morning' -> referenced in video clips as '@image:morning').",
    )
    prompt: str | None = Field(default=None, max_length=4000)
    existing_asset_id: str | None = Field(
        default=None,
        description="Optional existing image MediaAsset ID to bind to this handle without generating.",
    )

    @model_validator(mode="after")
    def _validate_step(self) -> ProductionImageStepSpec:
        if not self.existing_asset_id and not (self.prompt and self.prompt.strip()):
            raise ValueError("Each image step must specify either 'prompt' or 'existing_asset_id'.")
        return self


class ProductionImagesSpec(BaseModel):
    """Optional Keyframe Image generation stage (`chained_series` or `independent`)."""

    enabled: bool = True
    provider: Literal["nano_banana", "openai"] = "nano_banana"
    model_id: str | None = None
    mode: Literal["chained_series", "independent"] = "chained_series"
    quality: Literal["standard", "high"] = "standard"
    initial_reference_asset_id: str | None = Field(
        default=None,
        description="Optional starting reference image MediaAsset ID for Step #1 in chained_series mode.",
    )
    steps: list[ProductionImageStepSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_steps(self) -> ProductionImagesSpec:
        if self.enabled and not self.steps:
            raise ValueError("When images.enabled is true, provide at least 1 entry in 'images.steps'.")
        return self


class ProductionVideoClipSpec(BaseModel):
    """Single video clip specification within `videos.clips`."""

    name: str | None = Field(default=None, max_length=64)
    prompt: str = Field(..., min_length=3, max_length=4000)
    duration_seconds: int = Field(default=8, ge=3, le=16)
    speed: float = Field(
        default=1.0,
        ge=0.1,
        le=10.0,
        description=(
            "Playback speed multiplier applied to this clip before stitching "
            "(e.g. 0.5 for half-speed slow-motion, 1.5 for 1.5x speedup; default 1.0)."
        ),
    )
    start_image: str | None = Field(
        default=None,
        description=(
            "Optional start frame: '@image:<id_or_1_based_index>', '@asset:<asset_id>', "
            "'none' (omit / chain when chain_last_frame=true), or 'no_chain' (opt out of chaining)."
        ),
    )
    end_image: str | None = Field(
        default=None,
        description="Optional target end frame: '@image:<id_or_1_based_index>', '@asset:<asset_id>', or 'none'.",
    )
    use_previous_last_frame: bool | None = Field(
        default=None,
        description="Per-clip override for sequential last-frame chaining (False opts out on this clip).",
    )


class ProductionVideosSpec(BaseModel):
    """Multi-clip video generation configuration (Gemini Omni 1.2 Flash `/v1beta/interactions`)."""

    provider: str = "veo"
    model_id: str | None = Field(default="gemini-omni-1.2-flash")
    resolution: Literal["360p", "720p", "1080p", "4k"] | None = "720p"
    chain_last_frame: bool = Field(
        default=False,
        description="Extract each rendered clip's final frame via ffmpeg and feed it into the next clip's start frame.",
    )
    frame_pairing: Literal["manual", "consecutive_images", "step_start"] = "manual"
    clips: list[ProductionVideoClipSpec] = Field(..., min_length=1, max_length=24)


class ProductionStitchSpec(BaseModel):
    """Master `ffmpeg` video stitching and multi-track audio mixing configuration."""

    enabled: bool = True
    mode: Literal["auto", "copy", "reencode"] = "auto"
    crossfade_seconds: float = Field(default=0.5, ge=0.0, le=5.0)
    transition: str = Field(default="fade", max_length=32)
    smooth_slowmo: bool = Field(
        default=False,
        description="Apply optical-flow frame interpolation (ffmpeg minterpolate) on slowed-down clips (speed < 1.0).",
    )
    keep_clip_audio: bool = True
    clip_audio_volume: float = Field(default=1.0, ge=0.0, le=3.0)
    include_voiceover: bool = True
    voiceover_volume: float = Field(default=1.0, ge=0.0, le=3.0)
    voiceover_delay_seconds: float = Field(default=0.0, ge=0.0, le=60.0)
    include_music: bool = True
    music_volume: float = Field(default=0.22, ge=0.0, le=2.0)
    loop_music: bool = True
    music_fade_out_seconds: float = Field(default=1.5, ge=0.0, le=15.0)
    extend_mode: Literal["hold", "loop", "slow"] = Field(
        default="hold",
        description=(
            "How to lengthen the video when audio is longer than the clips: 'hold' the last frame, "
            "'loop' the stitched sequence, or 'slow' every clip down so the video fits the audio."
        ),
    )
    extend_to_audio: bool = Field(
        default=True,
        description=(
            "Hold the last video frame so the final video lasts as long as the voiceover "
            "(and explicitly timed music) instead of cutting the audio off when clips end."
        ),
    )


class CreateProductionJobRequest(BaseModel):
    """Unified end-to-end production request combining TTS, Music, Images, Video Clips, and Stitching."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "production_name": "studio_day_to_night_reel",
                "aspect_ratio": "16:9",
                "tts": {
                    "enabled": True,
                    "model_id": "eleven_v4",
                    "language_code": "en",
                    "text": "[warm, cinematic] Every creative project begins on an empty morning desk—and evolves frame by frame into a glowing midnight studio.",
                },
                "music": {
                    "enabled": True,
                    "model_id": "music_v2_5",
                    "prompt": "Warm ambient electronic underscore with gentle acoustic piano and subtle pulsing synth",
                    "force_instrumental": True,
                },
                "images": {
                    "enabled": True,
                    "provider": "nano_banana",
                    "mode": "chained_series",
                    "steps": [
                        {
                            "id": "morning",
                            "prompt": "Minimalist oak creator desk bathed in cool early morning sunlight",
                        },
                        {
                            "id": "setup",
                            "prompt": "Same oak desk and camera angle with sleek open laptop, studio monitors, and warm brass lamp",
                        },
                        {
                            "id": "night",
                            "prompt": "Same oak desk setup at night with starry skyline outside and warm amber lamp glow",
                        },
                    ],
                },
                "videos": {
                    "provider": "veo",
                    "model_id": "gemini-omni-1.2-flash",
                    "resolution": "720p",
                    "chain_last_frame": False,
                    "clips": [
                        {
                            "name": "morning_to_setup",
                            "prompt": "Smooth cinematic dolly-in as morning sunlight transitions into the full afternoon desk setup",
                            "start_image": "@image:morning",
                            "end_image": "@image:setup",
                            "duration_seconds": 8,
                        },
                        {
                            "name": "setup_to_night",
                            "prompt": "Seamless day-to-night studio time-lapse as daylight fades into warm lamp glow",
                            "start_image": "@image:setup",
                            "end_image": "@image:night",
                            "duration_seconds": 8,
                        },
                    ],
                },
                "stitch": {
                    "enabled": True,
                    "mode": "auto",
                    "crossfade_seconds": 0.5,
                    "transition": "fade",
                    "voiceover_volume": 1.0,
                    "music_volume": 0.22,
                    "music_fade_out_seconds": 1.5,
                },
            }
        }
    )

    production_name: str = Field(default="studio_production", min_length=1, max_length=120)
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    tts: ProductionTtsSpec | None = None
    music: ProductionMusicSpec | None = None
    images: ProductionImagesSpec | None = None
    videos: ProductionVideosSpec
    stitch: ProductionStitchSpec = Field(default_factory=ProductionStitchSpec)
