"""FastAPI router exposing 1:1 pass-through proxy endpoints for ElevenLabs Music and TTS."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Header, Path, Query, Request
from fastapi.responses import Response

from app.core.errors import ERROR_502_503_504_UPSTREAM
from app.modules.elevenlabs_proxy.schemas import (
    ElevenLabsAudioWithTimestampsResponse,
    ElevenLabsCompositionPlan,
    ElevenLabsMusicComposeRequest,
    ElevenLabsMusicDetailedRequest,
    ElevenLabsMusicPlanRequest,
    ElevenLabsTextToSpeechRequest,
)

router = APIRouter(prefix="/proxy/elevenlabs", tags=["elevenlabs-proxy"])

_ELEVENLABS_UPSTREAM_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {
        "description": "Invalid or unauthorized ElevenLabs `xi-api-key`.",
        "content": {
            "application/json": {
                "example": {
                    "detail": {
                        "status": "invalid_api_key",
                        "message": "Invalid API key",
                    }
                }
            }
        },
    },
    404: {
        "description": "Requested ElevenLabs `voice_id` or resource was not found.",
        "content": {
            "application/json": {
                "example": {
                    "detail": {
                        "status": "voice_not_found",
                        "message": "A voice with the voice_id unknown_voice was not found.",
                    }
                }
            }
        },
    },
    422: {
        "description": "ElevenLabs validation failure or prompt/plan policy rejection (`bad_prompt` / `bad_composition_plan`).",
        "content": {
            "application/json": {
                "examples": {
                    "bad_prompt": {
                        "summary": "ElevenLabs Music bad_prompt with compliant prompt_suggestion",
                        "value": {
                            "detail": {
                                "status": "bad_prompt",
                                "message": "The prompt violates content policy.",
                                "data": {
                                    "prompt_suggestion": "An epic orchestral rock instrumental with dramatic tempo shifts"
                                },
                            }
                        },
                    },
                    "validation_error": {
                        "summary": "Schema validation error",
                        "value": {
                            "detail": [
                                {
                                    "loc": ["body", "text"],
                                    "msg": "String should have at least 1 character",
                                    "type": "string_too_short",
                                }
                            ]
                        },
                    },
                }
            }
        },
    },
    429: {
        "description": "ElevenLabs rate or concurrent request limit exceeded.",
        "content": {
            "application/json": {
                "example": {
                    "detail": {
                        "status": "too_many_concurrent_requests",
                        "message": "Too many concurrent requests.",
                    }
                }
            }
        },
    },
    **ERROR_502_503_504_UPSTREAM,
}

_MUSIC_AUDIO_STREAM_200: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Streamed generated audio bytes directly from ElevenLabs Music.",
        "headers": {
            "song-id": {
                "description": "ElevenLabs generated song identifier.",
                "schema": {"type": "string", "example": "song_01j9z8x4k2m3n4p5q6r7"},
            },
            "request-id": {
                "description": "Upstream ElevenLabs request correlation ID.",
                "schema": {"type": "string", "example": "el_req_77a1b2c3"},
            },
        },
        "content": {
            "audio/mpeg": {"schema": {"type": "string", "format": "binary"}},
            "audio/wav": {"schema": {"type": "string", "format": "binary"}},
            "audio/ogg": {"schema": {"type": "string", "format": "binary"}},
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
        },
    }
}

_TTS_AUDIO_STREAM_200: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Streamed synthesized speech audio bytes directly from ElevenLabs TTS.",
        "headers": {
            "request-id": {
                "description": "Upstream ElevenLabs request ID (usable in `previous_request_ids` / `next_request_ids`).",
                "schema": {"type": "string", "example": "el_req_99a1b2c3"},
            },
            "history-item-id": {
                "description": "ElevenLabs history item identifier.",
                "schema": {"type": "string", "example": "hist_44f8a9c0"},
            },
            "character-cost": {
                "description": "Billed character count reported by ElevenLabs.",
                "schema": {"type": "string", "example": "84"},
            },
        },
        "content": {
            "audio/mpeg": {"schema": {"type": "string", "format": "binary"}},
            "audio/wav": {"schema": {"type": "string", "format": "binary"}},
            "audio/ogg": {"schema": {"type": "string", "format": "binary"}},
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
        },
    }
}

_MUSIC_COMPOSE_EXAMPLES: dict[str, Any] = {
    "prompt_instrumental": {
        "summary": "Compose music from prompt (`music_length_ms` + `force_instrumental`)",
        "description": "Exact 1:1 ElevenLabs `POST /v1/music` payload using `prompt` and `music_length_ms`.",
        "value": {
            "prompt": "Warm lo-fi chillhop beat with electric piano chords and soft vinyl crackle for a creator vlog",
            "music_length_ms": 30000,
            "model_id": "music_v2_5",
            "force_instrumental": True,
            "sign_with_c2pa": False,
        },
    },
    "composition_plan_v2_5": {
        "summary": "Compose music from a multi-chunk `composition_plan` (`music_v2_5`)",
        "description": "Exact 1:1 ElevenLabs `POST /v1/music` payload using chunk-based `composition_plan` and `seed`.",
        "value": {
            "model_id": "music_v2_5",
            "seed": 42,
            "respect_sections_durations": True,
            "composition_plan": {
                "chunks": [
                    {
                        "text": "[Intro] Ambient plucked marimba and warm sub pulse",
                        "duration_ms": 10000,
                        "positive_styles": ["minimal tech", "clean marimba", "105 bpm"],
                        "negative_styles": ["vocals", "heavy snare"],
                        "context_adherence": "high",
                    },
                    {
                        "text": "[Main] Driving analog synth groove for product showcase",
                        "duration_ms": 20000,
                        "positive_styles": ["modern electronic", "warm analog synth", "105 bpm"],
                        "negative_styles": ["vocals"],
                        "context_adherence": "high",
                    },
                ]
            },
        },
    },
}

_TTS_EXAMPLES: dict[str, Any] = {
    "eleven_v4_with_audio_tags": {
        "summary": "Eleven v4 TTS with inline `[audio tags]` and `language_code`",
        "description": "Exact 1:1 ElevenLabs `POST /v1/text-to-speech/{voice_id}` payload for `eleven_v4`.",
        "value": {
            "text": "[warm, measured] Every great video starts with a clear story. [soft pause] Here is how we built ours.",
            "model_id": "eleven_v4",
            "language_code": "en",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            },
        },
    },
    "eleven_v4_hindi_pvc": {
        "summary": "Eleven v4 Turbo Hindi synthesis with `clone_strength`",
        "description": "Exact 1:1 ElevenLabs payload for Hindi (`hi`) with Professional Voice Clone adherence.",
        "value": {
            "text": "[calm, inspiring] हर बेहतरीन वीडियो एक अच्छी कहानी से शुरू होता है।",
            "model_id": "eleven_v4_turbo",
            "language_code": "hi",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.8,
                "clone_strength": 0.2,
            },
        },
    },
    "multilingual_v2_continuity": {
        "summary": "Multi-segment prosody continuity (`previous_text` / `next_text`)",
        "description": "Exact 1:1 ElevenLabs payload using `previous_text`, `next_text`, and `apply_text_normalization`.",
        "value": {
            "text": "Chapter Two explores how sound shapes emotion.",
            "model_id": "eleven_multilingual_v2",
            "previous_text": "That concludes our introduction.",
            "next_text": "Listen closely to the subtle ambient bed underneath.",
            "apply_text_normalization": "auto",
            "voice_settings": {
                "stability": 0.55,
                "similarity_boost": 0.75,
                "style": 0.15,
                "speed": 1.0,
                "use_speaker_boost": True,
            },
        },
    },
}


# ── ElevenLabs Music 1:1 Proxy Endpoints ────────────────────────────────────


@router.post(
    "/v1/music",
    summary="Proxy ElevenLabs Music Compose (`POST /v1/music`)",
    response_class=Response,
    responses={**_MUSIC_AUDIO_STREAM_200, **_ELEVENLABS_UPSTREAM_ERROR_RESPONSES},
)
async def proxy_elevenlabs_music_compose(
    request: Request,
    body: Annotated[ElevenLabsMusicComposeRequest, Body(openapi_examples=_MUSIC_COMPOSE_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="ElevenLabs audio output format (e.g. `mp3_44100_128`, `mp3_48000_192`, `pcm_48000`).",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/music` request and stream the resulting audio file."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        "v1/music",
        json_body=body.model_dump(exclude_unset=True),
        query_params={"output_format": output_format, "enable_logging": enable_logging},
        incoming_xi_api_key=xi_api_key,
        stream_response=True,
    )


@router.post(
    "/v1/music/stream",
    summary="Proxy ElevenLabs Music Stream (`POST /v1/music/stream`)",
    response_class=Response,
    responses={**_MUSIC_AUDIO_STREAM_200, **_ELEVENLABS_UPSTREAM_ERROR_RESPONSES},
)
async def proxy_elevenlabs_music_stream(
    request: Request,
    body: Annotated[ElevenLabsMusicComposeRequest, Body(openapi_examples=_MUSIC_COMPOSE_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="ElevenLabs audio output format (e.g. `mp3_44100_128`, `mp3_48000_192`, `pcm_48000`).",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/music/stream` request and stream chunked audio bytes."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        "v1/music/stream",
        json_body=body.model_dump(exclude_unset=True),
        query_params={"output_format": output_format, "enable_logging": enable_logging},
        incoming_xi_api_key=xi_api_key,
        stream_response=True,
    )


@router.post(
    "/v1/music/detailed",
    summary="Proxy ElevenLabs Music Compose Detailed (`POST /v1/music/detailed`)",
    response_class=Response,
    responses={
        200: {
            "description": "Multipart/mixed stream containing JSON composition metadata and binary audio bytes.",
            "content": {
                "multipart/mixed": {"schema": {"type": "string", "format": "binary"}},
            },
        },
        **_ELEVENLABS_UPSTREAM_ERROR_RESPONSES,
    },
)
async def proxy_elevenlabs_music_detailed(
    request: Request,
    body: Annotated[ElevenLabsMusicDetailedRequest, Body(openapi_examples=_MUSIC_COMPOSE_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="ElevenLabs audio output format.",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/music/detailed` request and stream the `multipart/mixed` response."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        "v1/music/detailed",
        json_body=body.model_dump(exclude_unset=True),
        query_params={"output_format": output_format, "enable_logging": enable_logging},
        incoming_xi_api_key=xi_api_key,
        stream_response=True,
    )


@router.post(
    "/v1/music/plan",
    summary="Proxy ElevenLabs Music Composition Plan (`POST /v1/music/plan`)",
    response_model=ElevenLabsCompositionPlan,
    responses=_ELEVENLABS_UPSTREAM_ERROR_RESPONSES,
)
async def proxy_elevenlabs_music_plan(
    request: Request,
    body: ElevenLabsMusicPlanRequest,
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/music/plan` request (0 generation credits) and return the JSON plan."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        "v1/music/plan",
        json_body=body.model_dump(exclude_unset=True),
        query_params={"enable_logging": enable_logging},
        incoming_xi_api_key=xi_api_key,
        stream_response=False,
    )


# ── ElevenLabs Text-to-Speech 1:1 Proxy Endpoints ───────────────────────────


@router.post(
    "/v1/text-to-speech/{voice_id}",
    summary="Proxy ElevenLabs Text-to-Speech Convert (`POST /v1/text-to-speech/{voice_id}`)",
    response_class=Response,
    responses={**_TTS_AUDIO_STREAM_200, **_ELEVENLABS_UPSTREAM_ERROR_RESPONSES},
)
async def proxy_elevenlabs_tts_convert(
    request: Request,
    voice_id: Annotated[
        str,
        Path(
            description="ElevenLabs Voice ID (e.g. `JBFqnCBsd6RMkjVDRZzb`).",
            examples=["JBFqnCBsd6RMkjVDRZzb"],
        ),
    ],
    body: Annotated[ElevenLabsTextToSpeechRequest, Body(openapi_examples=_TTS_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="Audio format (e.g. `mp3_44100_128`, `mp3_44100_192`, `pcm_44100`, `wav_44100`, `opus_48000_128`).",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    optimize_streaming_latency: int | None = Query(
        default=None,
        ge=0,
        le=4,
        description="Deprecated latency optimization level (`0`–`4`).",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/text-to-speech/{voice_id}` payload and stream synthesized audio."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        f"v1/text-to-speech/{voice_id}",
        json_body=body.model_dump(exclude_unset=True),
        query_params={
            "output_format": output_format,
            "enable_logging": enable_logging,
            "optimize_streaming_latency": optimize_streaming_latency,
        },
        incoming_xi_api_key=xi_api_key,
        stream_response=True,
    )


@router.post(
    "/v1/text-to-speech/{voice_id}/stream",
    summary="Proxy ElevenLabs Text-to-Speech Stream (`POST /v1/text-to-speech/{voice_id}/stream`)",
    response_class=Response,
    responses={**_TTS_AUDIO_STREAM_200, **_ELEVENLABS_UPSTREAM_ERROR_RESPONSES},
)
async def proxy_elevenlabs_tts_stream(
    request: Request,
    voice_id: Annotated[
        str,
        Path(
            description="ElevenLabs Voice ID (e.g. `JBFqnCBsd6RMkjVDRZzb`).",
            examples=["JBFqnCBsd6RMkjVDRZzb"],
        ),
    ],
    body: Annotated[ElevenLabsTextToSpeechRequest, Body(openapi_examples=_TTS_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="Audio format (e.g. `mp3_44100_128`, `mp3_44100_192`, `pcm_44100`, `wav_44100`, `opus_48000_128`).",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    optimize_streaming_latency: int | None = Query(
        default=None,
        ge=0,
        le=4,
        description="Deprecated latency optimization level (`0`–`4`).",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/text-to-speech/{voice_id}/stream` payload and stream audio chunks."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        f"v1/text-to-speech/{voice_id}/stream",
        json_body=body.model_dump(exclude_unset=True),
        query_params={
            "output_format": output_format,
            "enable_logging": enable_logging,
            "optimize_streaming_latency": optimize_streaming_latency,
        },
        incoming_xi_api_key=xi_api_key,
        stream_response=True,
    )


@router.post(
    "/v1/text-to-speech/{voice_id}/with-timestamps",
    summary="Proxy ElevenLabs TTS With Timestamps (`POST /v1/text-to-speech/{voice_id}/with-timestamps`)",
    response_model=ElevenLabsAudioWithTimestampsResponse,
    responses=_ELEVENLABS_UPSTREAM_ERROR_RESPONSES,
)
async def proxy_elevenlabs_tts_with_timestamps(
    request: Request,
    voice_id: Annotated[
        str,
        Path(
            description="ElevenLabs Voice ID (e.g. `JBFqnCBsd6RMkjVDRZzb`).",
            examples=["JBFqnCBsd6RMkjVDRZzb"],
        ),
    ],
    body: Annotated[ElevenLabsTextToSpeechRequest, Body(openapi_examples=_TTS_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="Audio format (e.g. `mp3_44100_128`, `mp3_44100_192`, `pcm_44100`, `wav_44100`).",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    optimize_streaming_latency: int | None = Query(
        default=None,
        ge=0,
        le=4,
        description="Deprecated latency optimization level (`0`–`4`).",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/text-to-speech/{voice_id}/with-timestamps` request and return base64 audio + character alignments."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        f"v1/text-to-speech/{voice_id}/with-timestamps",
        json_body=body.model_dump(exclude_unset=True),
        query_params={
            "output_format": output_format,
            "enable_logging": enable_logging,
            "optimize_streaming_latency": optimize_streaming_latency,
        },
        incoming_xi_api_key=xi_api_key,
        stream_response=False,
    )


@router.post(
    "/v1/text-to-speech/{voice_id}/stream/with-timestamps",
    summary="Proxy ElevenLabs TTS Stream With Timestamps (`POST /v1/text-to-speech/{voice_id}/stream/with-timestamps`)",
    response_class=Response,
    responses={
        200: {
            "description": "Chunked JSON stream of base64 audio slices paired with character alignments.",
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ElevenLabsAudioWithTimestampsResponse"}
                }
            },
        },
        **_ELEVENLABS_UPSTREAM_ERROR_RESPONSES,
    },
)
async def proxy_elevenlabs_tts_stream_with_timestamps(
    request: Request,
    voice_id: Annotated[
        str,
        Path(
            description="ElevenLabs Voice ID (e.g. `JBFqnCBsd6RMkjVDRZzb`).",
            examples=["JBFqnCBsd6RMkjVDRZzb"],
        ),
    ],
    body: Annotated[ElevenLabsTextToSpeechRequest, Body(openapi_examples=_TTS_EXAMPLES)],
    output_format: str | None = Query(
        default=None,
        description="Audio format (e.g. `mp3_44100_128`, `mp3_44100_192`, `pcm_44100`, `wav_44100`).",
    ),
    enable_logging: bool | None = Query(
        default=None,
        description="When false, enables zero-retention mode on ElevenLabs enterprise accounts.",
    ),
    optimize_streaming_latency: int | None = Query(
        default=None,
        ge=0,
        le=4,
        description="Deprecated latency optimization level (`0`–`4`).",
    ),
    xi_api_key: str | None = Header(
        default=None,
        alias="xi-api-key",
        description="Optional fallback ElevenLabs API key when `ELEVENLABS_API_KEY` is not set on the server.",
    ),
) -> Response:
    """Forward an exact ElevenLabs `POST /v1/text-to-speech/{voice_id}/stream/with-timestamps` request and stream timestamped JSON chunks."""
    return await request.app.state.elevenlabs_proxy_service.proxy_post(
        f"v1/text-to-speech/{voice_id}/stream/with-timestamps",
        json_body=body.model_dump(exclude_unset=True),
        query_params={
            "output_format": output_format,
            "enable_logging": enable_logging,
            "optimize_streaming_latency": optimize_streaming_latency,
        },
        incoming_xi_api_key=xi_api_key,
        stream_response=True,
    )
