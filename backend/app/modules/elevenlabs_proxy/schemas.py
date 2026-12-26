"""Exact 1:1 Pydantic schemas mirroring ElevenLabs Music and Text-to-Speech REST API payloads."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ── ElevenLabs Music Wire Schemas (/v1/music, /v1/music/stream, /v1/music/detailed, /v1/music/plan) ──


class ElevenLabsTimeRange(BaseModel):
    """Millisecond range within a referenced ElevenLabs song."""

    model_config = ConfigDict(extra="allow")

    start_ms: int = Field(..., ge=0, description="Start offset in milliseconds.")
    end_ms: int = Field(..., gt=0, description="End offset in milliseconds.")


class ElevenLabsAudioRefChunk(BaseModel):
    """Audio reference chunk pointing to a segment of a previously generated ElevenLabs song."""

    model_config = ConfigDict(extra="allow")

    song_id: str = Field(..., min_length=1, description="Referenced ElevenLabs song_id.")
    range: ElevenLabsTimeRange


class ElevenLabsGenerationChunkInput(BaseModel):
    """Timed generation chunk in an ElevenLabs Music v2.5 `CompositionPlan`."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "text": "[Intro] Warm analog synth pad with subtle vinyl crackle",
                "duration_ms": 10000,
                "positive_styles": ["lofi hip-hop", "warm rhodes", "82 bpm", "instrumental"],
                "negative_styles": ["vocals", "heavy distortion"],
                "context_adherence": "high",
            }
        },
    )

    text: str = Field(..., description="Section header / lyrics / musical cue text.")
    duration_ms: int = Field(..., ge=3000, le=120000, description="Section duration in milliseconds.")
    positive_styles: list[str] = Field(..., description="Styles and instruments to include in this chunk.")
    negative_styles: list[str] | None = Field(
        default=None,
        description="Styles and instruments to exclude in this chunk.",
    )
    context_adherence: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description="How closely this chunk follows adjacent chunks ('low', 'medium', 'high').",
    )
    conditioning_ref: ElevenLabsAudioRefChunk | None = Field(
        default=None,
        description="Optional conditioning reference audio slice.",
    )
    condition_strength: Literal["low", "medium", "high", "xhigh"] | None = Field(
        default=None,
        description="Adherence strength when conditioning_ref is provided.",
    )


class ElevenLabsCompositionPlan(BaseModel):
    """Chunk-based ElevenLabs Music v2.5 composition plan (`chunks`)."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "chunks": [
                    {
                        "text": "[Intro] Warm Rhodes chords and soft rimshot",
                        "duration_ms": 10000,
                        "positive_styles": ["chillhop", "warm electric piano", "82 bpm"],
                        "negative_styles": ["vocals"],
                        "context_adherence": "high",
                    },
                    {
                        "text": "[Main Groove] Laid-back beat carved for spoken voiceover",
                        "duration_ms": 20000,
                        "positive_styles": ["chillhop", "upright bass", "soft snare", "82 bpm"],
                        "negative_styles": ["vocals", "lead solo"],
                        "context_adherence": "high",
                    },
                ]
            }
        },
    )

    chunks: list[ElevenLabsGenerationChunkInput | ElevenLabsAudioRefChunk] = Field(
        ...,
        min_length=1,
        description="Ordered sequence of timed generation or audio-reference chunks.",
    )


class ElevenLabsSongSection(BaseModel):
    """Legacy / v1 section-based song structure (`MusicPrompt.sections`)."""

    model_config = ConfigDict(extra="allow")

    section_name: str
    positive_local_styles: list[str]
    negative_local_styles: list[str]
    duration_ms: int = Field(..., ge=3000, le=120000)
    lines: list[str]
    source_from: dict[str, Any] | None = None


class ElevenLabsMusicPrompt(BaseModel):
    """Section-based ElevenLabs `MusicPrompt` format (`positive_global_styles` + `sections`)."""

    model_config = ConfigDict(extra="allow")

    positive_global_styles: list[str]
    negative_global_styles: list[str]
    sections: list[ElevenLabsSongSection]


class ElevenLabsMusicComposeRequest(BaseModel):
    """Exact 1:1 request body for ElevenLabs `POST /v1/music` and `POST /v1/music/stream`."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "prompt": "Warm lo-fi chillhop beat with electric piano chords and soft vinyl crackle for a creator vlog",
                "music_length_ms": 30000,
                "model_id": "music_v2_5",
                "force_instrumental": True,
                "sign_with_c2pa": False,
            }
        },
    )

    prompt: str | None = Field(
        default=None,
        description="Natural-language music prompt (mutually exclusive with `composition_plan`).",
    )
    composition_plan: ElevenLabsCompositionPlan | ElevenLabsMusicPrompt | None = Field(
        default=None,
        description="Structured ElevenLabs `CompositionPlan` (`chunks`) or `MusicPrompt` (`sections`).",
    )
    music_length_ms: int | None = Field(
        default=None,
        ge=3000,
        le=600000,
        description="Target track duration in milliseconds (3,000–600,000 ms) when using `prompt`.",
    )
    model_id: str | None = Field(
        default=None,
        description="ElevenLabs music model identifier (e.g. `music_v2_5` or `music_v1`).",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional random seed for deterministic composition plan rendering.",
    )
    force_instrumental: bool | None = Field(
        default=None,
        description="If true, guarantees generated music has no vocals (applicable with `prompt`).",
    )
    finetune_id: str | None = Field(
        default=None,
        description="Optional custom finetune identifier.",
    )
    finetune_strength: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional custom finetune adherence strength (0.0–1.0).",
    )
    respect_sections_durations: bool | None = Field(
        default=None,
        description="Controls whether section durations in `composition_plan` are strictly enforced.",
    )
    store_for_inpainting: bool | None = Field(
        default=None,
        description="Whether to store the generated song for future section inpainting.",
    )
    sign_with_c2pa: bool | None = Field(
        default=None,
        description="Whether to sign generated MP3 audio with C2PA provenance metadata.",
    )


class ElevenLabsMusicDetailedRequest(ElevenLabsMusicComposeRequest):
    """Exact 1:1 request body for ElevenLabs `POST /v1/music/detailed`."""

    with_timestamps: bool | None = Field(
        default=None,
        description="Include word/section timestamps in the multipart metadata payload.",
    )
    with_waveform_visual: bool | None = Field(
        default=None,
        description="Include waveform visualization data in the multipart metadata payload.",
    )


class ElevenLabsMusicPlanRequest(BaseModel):
    """Exact 1:1 request body for ElevenLabs `POST /v1/music/plan`."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "prompt": "Upbeat minimalist tech product reveal with marimba plucks and warm analog sub-bass",
                "music_length_ms": 30000,
                "model_id": "music_v2_5",
            }
        },
    )

    prompt: str = Field(
        ...,
        min_length=1,
        description="Prompt describing the desired musical composition or modification.",
    )
    music_length_ms: int | None = Field(
        default=None,
        ge=3000,
        le=600000,
        description="Optional target total duration in milliseconds (3,000–600,000 ms).",
    )
    source_composition_plan: ElevenLabsCompositionPlan | ElevenLabsMusicPrompt | None = Field(
        default=None,
        description="Optional existing composition plan to refine using `prompt`.",
    )
    model_id: str | None = Field(
        default=None,
        description="ElevenLabs music model identifier (e.g. `music_v2_5`).",
    )


# ── ElevenLabs Text-to-Speech Wire Schemas (/v1/text-to-speech/{voice_id}[/stream][/with-timestamps]) ──


class ElevenLabsVoiceSettings(BaseModel):
    """Exact 1:1 `voice_settings` object accepted by ElevenLabs Text-to-Speech endpoints."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            }
        },
    )

    stability: float | None = Field(default=None, ge=0.0, le=1.0)
    similarity_boost: float | None = Field(default=None, ge=0.0, le=1.0)
    style: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Style exaggeration (v2 models only; omit on `eleven_v4` / `eleven_v4_turbo`).",
    )
    use_speaker_boost: bool | None = Field(
        default=None,
        description="Speaker similarity boost flag (v2 models).",
    )
    speed: float | None = Field(
        default=None,
        ge=0.7,
        le=1.2,
        description="Playback speed multiplier (v2/v2.5 models; omit on `eleven_v4`).",
    )
    clone_strength: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Professional Voice Clone adherence on Eleven v4 (`0.0`–`1.0`).",
    )


class ElevenLabsPronunciationDictionaryLocator(BaseModel):
    """Exact 1:1 `PronunciationDictionaryVersionLocator` entry for ElevenLabs TTS."""

    model_config = ConfigDict(extra="allow")

    pronunciation_dictionary_id: str = Field(
        ...,
        min_length=1,
        description="Identifier of the ElevenLabs pronunciation dictionary.",
    )
    version_id: str | None = Field(
        default=None,
        description="Optional specific version ID of the pronunciation dictionary.",
    )


class ElevenLabsAudioEffects(BaseModel):
    """Exact 1:1 `audio_effects` (`EffectsSpecInput`) object for ElevenLabs TTS."""

    model_config = ConfigDict(extra="allow")

    filter_preset_id: str | None = None
    distance: float | None = None
    environment_id: str | None = None
    background_noise_id: str | None = None
    send_level: float | None = None
    pan: float | None = None


class ElevenLabsTextToSpeechRequest(BaseModel):
    """Exact 1:1 request body for ElevenLabs `POST /v1/text-to-speech/{voice_id}` (& `/stream`, `/with-timestamps`)."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "text": "[warm, measured] Every great video starts with a clear story. [soft pause] Here is how we built ours.",
                "model_id": "eleven_v4",
                "language_code": "en",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                },
            }
        },
    )

    text: str = Field(
        ...,
        min_length=1,
        description="Text to synthesize into speech (supports inline `[audio tags]` on `eleven_v4`).",
    )
    model_id: str | None = Field(
        default=None,
        description="ElevenLabs TTS model ID (e.g. `eleven_v4`, `eleven_v4_turbo`, `eleven_multilingual_v2`, `eleven_flash_v2_5`).",
    )
    language_code: str | None = Field(
        default=None,
        description="ISO 639-1/639-3 language code (e.g. `en`, `hi`). Supported on `eleven_v4`, `eleven_v4_turbo`, and `eleven_flash_v2_5`.",
    )
    voice_settings: ElevenLabsVoiceSettings | None = Field(
        default=None,
        description="Per-request voice settings overriding stored voice defaults.",
    )
    pronunciation_dictionary_locators: list[ElevenLabsPronunciationDictionaryLocator] | None = Field(
        default=None,
        max_length=3,
        description="Up to 3 pronunciation dictionary version locators applied in order.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=4_294_967_295,
        description="Optional deterministic sampling seed (`0`–`4294967295`).",
    )
    previous_text: str | None = Field(
        default=None,
        description="Text preceding this segment to improve prosody continuity.",
    )
    next_text: str | None = Field(
        default=None,
        description="Text following this segment to improve prosody continuity.",
    )
    previous_request_ids: list[str] | None = Field(
        default=None,
        max_length=3,
        description="Up to 3 prior ElevenLabs `request-id` values for multi-chunk continuity.",
    )
    next_request_ids: list[str] | None = Field(
        default=None,
        max_length=3,
        description="Up to 3 subsequent ElevenLabs `request-id` values for multi-chunk continuity.",
    )
    use_pvc_as_ivc: bool | None = Field(
        default=None,
        description="Use the Instant Voice Clone representation of a Professional Voice Clone.",
    )
    apply_text_normalization: Literal["auto", "on", "off"] | None = Field(
        default=None,
        description="Text normalization mode (`auto`, `on`, or `off`).",
    )
    apply_language_text_normalization: bool | None = Field(
        default=None,
        description="Language-specific text normalization toggle.",
    )
    audio_effects: ElevenLabsAudioEffects | None = Field(
        default=None,
        description="Optional spatial/reverb/filter audio effects applied to generated speech.",
    )


class ElevenLabsAlignmentDTO(BaseModel):
    """Character-level timing alignment returned by ElevenLabs `/with-timestamps` endpoints."""

    model_config = ConfigDict(extra="allow")

    characters: list[str]
    character_start_times_seconds: list[float]
    character_end_times_seconds: list[float]


class ElevenLabsAudioWithTimestampsResponse(BaseModel):
    """Response schema returned by ElevenLabs `POST /v1/text-to-speech/{voice_id}/with-timestamps`."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "audio_base64": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjYwLjE2LjEwMAAAAAAAAAAAAAAA",
                "alignment": {
                    "characters": ["H", "e", "l", "l", "o"],
                    "character_start_times_seconds": [0.0, 0.05, 0.11, 0.17, 0.24],
                    "character_end_times_seconds": [0.05, 0.11, 0.17, 0.24, 0.36],
                },
                "normalized_alignment": {
                    "characters": ["H", "e", "l", "l", "o"],
                    "character_start_times_seconds": [0.0, 0.05, 0.11, 0.17, 0.24],
                    "character_end_times_seconds": [0.05, 0.11, 0.17, 0.24, 0.36],
                },
            }
        },
    )

    audio_base64: str = Field(..., description="Base64-encoded audio bytes.")
    alignment: ElevenLabsAlignmentDTO | None = None
    normalized_alignment: ElevenLabsAlignmentDTO | None = None
