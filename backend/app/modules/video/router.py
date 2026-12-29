"""FastAPI router for the Video Studio webapp screen."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, Request, status

from app.core.auth import get_current_user_id
from app.core.errors import (
    ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
    ERROR_404_NOT_FOUND,
    ERROR_429_RATE_LIMITED,
    ERROR_502_503_504_UPSTREAM,
)
from app.core.jobs import GenerationJob
from app.modules.video.schemas import GenerateVideoJobRequest

router = APIRouter(tags=["video"])


@router.post(
    "/projects/{project_id}/videos/jobs",
    summary="Enqueue Async Google Veo Video Generation Job",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {
            "description": "Google Veo video generation job queued and 50 credits reserved.",
            "content": {
                "application/json": {
                    "example": {
                        "id": "job_9d41b872ef90",
                        "project_id": "proj_default",
                        "user_id": "dev-user",
                        "modality": "video",
                        "provider": "veo",
                        "model_id": "gemini-omni-1.2-flash",
                        "status": "queued",
                        "progress": 0,
                        "credit_cost": 50,
                        "result_asset_id": None,
                        "error": None,
                        "created_at": "2026-12-26T18:15:00Z",
                        "updated_at": "2026-12-26T18:15:00Z",
                    }
                }
            },
        },
        **ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
        **ERROR_404_NOT_FOUND,
        **ERROR_429_RATE_LIMITED,
        **ERROR_502_503_504_UPSTREAM,
    },
)
async def enqueue_video_job(
    project_id: str,
    body: Annotated[
        GenerateVideoJobRequest,
        Body(
            openapi_examples={
                "veo_text_to_video": {
                    "summary": "Text-to-Video 16:9 B-roll generation",
                    "description": "Generates an 8-second widescreen B-roll clip directly from a text prompt using Gemini Omni 1.2 Flash.",
                    "value": {
                        "provider": "veo",
                        "model_id": "gemini-omni-1.2-flash",
                        "prompt": "Aerial drone glide over misty Pacific Northwest pine ridges at sunrise, cinematic anamorphic lens",
                        "aspect_ratio": "16:9",
                        "duration_seconds": 8,
                    },
                },
                "veo_image_to_video_chained": {
                    "summary": "Image-to-Video animation chained from an Image Studio asset",
                    "description": "Animates an existing `image` `MediaAsset` (`reference_image_asset_id`) generated in Image Studio.",
                    "value": {
                        "provider": "veo",
                        "model_id": "gemini-omni-1.2-flash",
                        "prompt": "Gentle camera push-in while warm golden window light shifts across the desk",
                        "aspect_ratio": "16:9",
                        "duration_seconds": 8,
                        "reference_image_asset_id": "ast_9f31c0a2b4e1",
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
    """Enqueue an async video generation job (Google Veo, with optional image-to-video)."""
    return request.app.state.video_service.enqueue_generate(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
