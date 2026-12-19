"""FastAPI router for the Music Studio webapp screen."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Request, status

from app.core.auth import get_current_user_id
from app.core.jobs import GenerationJob
from app.modules.music.schemas import (
    ComposeMusicJobRequest,
    CompositionPlanDTO,
    CreateMusicPlanRequest,
    MusicPresetDTO,
)

router = APIRouter(tags=["music"])


@router.get("/music/presets", response_model=list[MusicPresetDTO])
async def list_music_presets(request: Request) -> list[MusicPresetDTO]:
    """Return starter video background music composition plans."""
    return request.app.state.music_service.list_presets()


@router.post(
    "/projects/{project_id}/music/plans",
    response_model=CompositionPlanDTO,
)
async def create_music_plan(
    project_id: str,
    body: CreateMusicPlanRequest,
    request: Request,
    _user_id: str = Depends(get_current_user_id),
) -> CompositionPlanDTO:
    """Draft an editable multi-section composition plan from a prompt (0 credits)."""
    del project_id  # Scoped for future DB persistence of draft plans per project
    return await request.app.state.music_service.create_plan(body)


@router.post(
    "/projects/{project_id}/music/jobs",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_music_job(
    project_id: str,
    body: ComposeMusicJobRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> GenerationJob:
    """Enqueue an async background music generation job and return a pollable job ID."""
    return request.app.state.music_service.enqueue_compose(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
