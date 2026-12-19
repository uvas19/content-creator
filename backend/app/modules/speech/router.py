"""FastAPI router for the Voiceover Studio webapp screen."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Query, Request, status

from app.core.auth import get_current_user_id
from app.core.jobs import GenerationJob
from app.modules.speech.schemas import SynthesizeSpeechJobRequest, VoiceDTO

router = APIRouter(tags=["speech"])


@router.get("/speech/voices", response_model=list[VoiceDTO])
async def list_speech_voices(
    request: Request,
    provider: str = Query(default="elevenlabs"),
    _user_id: str = Depends(get_current_user_id),
) -> list[VoiceDTO]:
    """Return available TTS voices (with sample preview URLs when configured)."""
    return await request.app.state.speech_service.list_voices(provider_name=provider)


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
