"""FastAPI router for the Voiceover Studio webapp screen."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, Query, Request, status

from app.core.auth import get_current_user_id
from app.core.errors import (
    ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
    ERROR_400_VALIDATION,
    ERROR_404_NOT_FOUND,
    ERROR_429_RATE_LIMITED,
    ERROR_502_503_504_UPSTREAM,
)
from app.core.jobs import GenerationJob
from app.modules.speech.schemas import (
    SpeechVoiceProfilesDTO,
    SynthesizeSpeechJobRequest,
    VoiceDTO,
)

router = APIRouter(tags=["speech"])


@router.get(
    "/speech/profiles",
    summary="Get Default English & Hindi Voice Profiles",
    response_model=SpeechVoiceProfilesDTO,
    responses=ERROR_400_VALIDATION,
)
async def get_speech_voice_profiles(
    request: Request,
    provider: str = Query(default="elevenlabs", description="Speech provider identifier."),
    _user_id: str = Depends(get_current_user_id),
) -> SpeechVoiceProfilesDTO:
    """Return configured and recommended default Voice IDs per language (e.g. 'en', 'hi')."""
    return request.app.state.speech_service.get_voice_profiles(provider_name=provider)


@router.get(
    "/speech/voices",
    summary="List Available ElevenLabs Voices",
    response_model=list[VoiceDTO],
    responses={
        **ERROR_400_VALIDATION,
        **ERROR_429_RATE_LIMITED,
        **ERROR_502_503_504_UPSTREAM,
    },
)
async def list_speech_voices(
    request: Request,
    provider: str = Query(default="elevenlabs", description="Speech provider identifier."),
    _user_id: str = Depends(get_current_user_id),
) -> list[VoiceDTO]:
    """Return available TTS voices (pinned EN/HI voices first, then custom/cloned, then premade)."""
    return await request.app.state.speech_service.list_voices(provider_name=provider)


@router.get(
    "/speech/voices/{voice_id}",
    summary="Lookup Custom Voice ID Metadata & Preview",
    response_model=VoiceDTO,
    responses={
        **ERROR_400_VALIDATION,
        **ERROR_404_NOT_FOUND,
        **ERROR_429_RATE_LIMITED,
        **ERROR_502_503_504_UPSTREAM,
    },
)
async def get_speech_voice(
    voice_id: str,
    request: Request,
    provider: str = Query(default="elevenlabs", description="Speech provider identifier."),
    _user_id: str = Depends(get_current_user_id),
) -> VoiceDTO:
    """Resolve metadata and sample preview URL for any custom ElevenLabs Voice ID (0 credits)."""
    return await request.app.state.speech_service.get_voice(voice_id, provider_name=provider)


@router.post(
    "/projects/{project_id}/speech/jobs",
    summary="Enqueue Async Eleven v4 Text-to-Speech Job",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {
            "description": "Voiceover synthesis job queued and credits reserved.",
            "content": {
                "application/json": {
                    "example": {
                        "id": "job_4e82a109bc31",
                        "project_id": "proj_default",
                        "user_id": "dev-user",
                        "modality": "speech",
                        "provider": "elevenlabs",
                        "model_id": "eleven_v4",
                        "status": "queued",
                        "progress": 0,
                        "credit_cost": 2,
                        "result_asset_id": None,
                        "error": None,
                        "created_at": "2026-12-26T18:00:00Z",
                        "updated_at": "2026-12-26T18:00:00Z",
                    }
                }
            },
        },
        **ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
        **ERROR_429_RATE_LIMITED,
        **ERROR_502_503_504_UPSTREAM,
    },
)
async def enqueue_speech_job(
    project_id: str,
    body: Annotated[
        SynthesizeSpeechJobRequest,
        Body(
            openapi_examples={
                "english_v4_with_audio_tags": {
                    "summary": "Eleven v4 English voiceover with inline [audio tags]",
                    "description": "Uses `eleven_v4` with expressive inline performance cues and explicit `voice_id`.",
                    "value": {
                        "provider": "elevenlabs",
                        "model_id": "eleven_v4",
                        "voice_id": "JBFqnCBsd6RMkjVDRZzb",
                        "voice_name": "George",
                        "text": "[warm, measured] Every great video starts with a clear story. [soft pause] Let's build yours.",
                        "language_code": "en",
                        "output_format": "mp3_44100_128",
                        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
                    },
                },
                "hindi_devanagari_auto_profile": {
                    "summary": "Hindi (Devanagari) script auto-routed to Hindi voice profile",
                    "description": "Omits `voice_id` so the backend automatically selects the configured Hindi (`hi`) voice profile.",
                    "value": {
                        "provider": "elevenlabs",
                        "model_id": "eleven_v4",
                        "text": "[calm, inspiring] हर बेहतरीन वीडियो एक अच्छी कहानी से शुरू होता है।",
                        "language_code": "hi",
                        "output_format": "mp3_44100_192",
                    },
                },
                "pvc_clone_strength": {
                    "summary": "Eleven v4 Turbo with Professional Voice Clone adherence",
                    "description": "Uses low-latency `eleven_v4_turbo` with `clone_strength` tuned for a cloned voice.",
                    "value": {
                        "provider": "elevenlabs",
                        "model_id": "eleven_v4_turbo",
                        "voice_id": "custom_pvc_voice_id_123",
                        "text": "[excited] Welcome back to this week's creator breakdown!",
                        "output_format": "wav_44100",
                        "voice_settings": {
                            "stability": 0.45,
                            "similarity_boost": 0.8,
                            "clone_strength": 0.2,
                        },
                    },
                },
            }
        ),
    ],
    request: Request,
    user_id: str = Depends(get_current_user_id),
    idempotency_key: str | None = Header(
        default=None,
        alias="Idempotency-Key",
        description="Optional unique idempotency token preventing duplicate job creation on retry.",
    ),
) -> GenerationJob:
    """Enqueue an async ElevenLabs Text-to-Speech synthesis job."""
    return request.app.state.speech_service.enqueue_synthesize(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
