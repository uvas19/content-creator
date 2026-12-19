"""FastAPI router for the Voiceover Studio webapp screen."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Query, Request, status

from app.core.auth import get_current_user_id
from app.core.jobs import GenerationJob
from app.modules.speech.schemas import (
    SpeechVoiceProfilesDTO,
    SynthesizeSpeechJobRequest,
    VoiceDTO,
)

router = APIRouter(tags=["speech"])


@router.get("/speech/profiles", response_model=SpeechVoiceProfilesDTO)
async def get_speech_voice_profiles(
    request: Request,
    provider: str = Query(default="elevenlabs"),
    _user_id: str = Depends(get_current_user_id),
) -> SpeechVoiceProfilesDTO:
    """Return configured and recommended default Voice IDs per language (e.g. 'en', 'hi')."""
    return request.app.state.speech_service.get_voice_profiles(provider_name=provider)


@router.get("/speech/voices", response_model=list[VoiceDTO])
async def list_speech_voices(
    request: Request,
    provider: str = Query(default="elevenlabs"),
    _user_id: str = Depends(get_current_user_id),
) -> list[VoiceDTO]:
    """Return available TTS voices (pinned EN/HI voices first, then custom/cloned, then premade)."""
    return await request.app.state.speech_service.list_voices(provider_name=provider)


@router.get("/speech/voices/{voice_id}", response_model=VoiceDTO)
async def get_speech_voice(
    voice_id: str,
    request: Request,
    provider: str = Query(default="elevenlabs"),
    _user_id: str = Depends(get_current_user_id),
) -> VoiceDTO:
    """Resolve metadata and sample preview URL for any custom ElevenLabs Voice ID (0 credits)."""
    return await request.app.state.speech_service.get_voice(voice_id, provider_name=provider)


@router.post(
    "/projects/{project_id}/speech/jobs",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_speech_job(
    project_id: str,
    body: SynthesizeSpeechJobRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> GenerationJob:
    """Enqueue an async ElevenLabs Text-to-Speech synthesis job."""
    return request.app.state.speech_service.enqueue_synthesize(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
