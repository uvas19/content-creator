"""FastAPI router for the Music Studio webapp screen."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, Request, status

from app.core.auth import get_current_user_id
from app.core.errors import (
    ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
    ERROR_429_RATE_LIMITED,
    ERROR_502_503_504_UPSTREAM,
    SYNC_PROVIDER_ERROR_RESPONSES,
)
from app.core.jobs import GenerationJob
from app.modules.music.schemas import (
    ComposeMusicJobRequest,
    CompositionPlanDTO,
    CreateMusicPlanRequest,
    MusicPresetDTO,
)

router = APIRouter(tags=["music"])


@router.get(
    "/music/presets",
    summary="List Starter Background Music Presets",
    response_model=list[MusicPresetDTO],
)
async def list_music_presets(request: Request) -> list[MusicPresetDTO]:
    """Return starter video background music composition plans."""
    return request.app.state.music_service.list_presets()


@router.post(
    "/projects/{project_id}/music/plans",
    summary="Draft Multi-Section Music Composition Plan (0 Credits)",
    response_model=CompositionPlanDTO,
    responses=SYNC_PROVIDER_ERROR_RESPONSES,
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
    summary="Enqueue Async Background Music Composition Job",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {
            "description": "Background music composition job queued and 15 credits reserved.",
            "content": {
                "application/json": {
                    "example": {
                        "id": "job_7c19f023ad10",
                        "project_id": "proj_default",
                        "user_id": "dev-user",
                        "modality": "music",
                        "provider": "elevenlabs",
                        "model_id": "music_v2_5",
                        "status": "queued",
                        "progress": 0,
                        "credit_cost": 15,
                        "result_asset_id": None,
                        "error": None,
                        "created_at": "2026-12-26T18:05:00Z",
                        "updated_at": "2026-12-26T18:05:00Z",
                    }
                }
            },
        },
        **ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
        **ERROR_429_RATE_LIMITED,
        **ERROR_502_503_504_UPSTREAM,
    },
)
async def enqueue_music_job(
    project_id: str,
    body: Annotated[
        ComposeMusicJobRequest,
        Body(
            openapi_examples={
                "from_quick_prompt": {
                    "summary": "Compose instrumental background track from a single prompt",
                    "description": "Fastest one-shot mode: provide `prompt` and `duration_ms` without drafting a plan first.",
                    "value": {
                        "provider": "elevenlabs",
                        "model_id": "music_v2_5",
                        "prompt": "Warm lo-fi chillhop beat with electric piano chords and subtle vinyl texture for a creator vlog",
                        "duration_ms": 30000,
                        "force_instrumental": True,
                        "output_format": "mp3_48000_192",
                    },
                },
                "from_composition_plan": {
                    "summary": "Compose from a multi-section CompositionPlanDTO with seed",
                    "description": "Deterministic section-timed composition using `composition_plan` and optional `seed`.",
                    "value": {
                        "provider": "elevenlabs",
                        "model_id": "music_v2_5",
                        "composition_plan": {
                            "chunks": [
                                {
                                    "text": "[Intro] Ambient plucked marimba and sub pulse",
                                    "duration_ms": 10000,
                                    "positive_styles": ["minimal tech", "clean marimba", "105 bpm"],
                                    "negative_styles": ["vocals", "heavy snare"],
                                    "context_adherence": "high",
                                },
                                {
                                    "text": "[Build] Driving synth arpeggio for product reveal",
                                    "duration_ms": 20000,
                                    "positive_styles": ["modern electronic", "warm analog synth", "105 bpm"],
                                    "negative_styles": ["vocals"],
                                    "context_adherence": "high",
                                },
                            ]
                        },
                        "force_instrumental": True,
                        "output_format": "mp3_48000_320",
                        "seed": 42,
                        "sign_with_c2pa": True,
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
    """Enqueue an async background music generation job and return a pollable job ID."""
    return request.app.state.music_service.enqueue_compose(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
