"""FastAPI router for the Image Studio webapp screen."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, Request, status

from app.core.auth import get_current_user_id
from app.core.errors import (
    ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
    ERROR_429_RATE_LIMITED,
    ERROR_502_503_504_UPSTREAM,
)
from app.core.jobs import GenerationJob
from app.modules.images.schemas import GenerateImageJobRequest

router = APIRouter(tags=["images"])


@router.post(
    "/projects/{project_id}/images/jobs",
    summary="Enqueue Async Image Generation Job (Nano Banana or OpenAI)",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {
            "description": "Image generation job queued and credits reserved.",
            "content": {
                "application/json": {
                    "example": {
                        "id": "job_2b64e91a8d04",
                        "project_id": "proj_default",
                        "user_id": "dev-user",
                        "modality": "image",
                        "provider": "nano_banana",
                        "model_id": "gemini-2.5-flash-image",
                        "status": "queued",
                        "progress": 0,
                        "credit_cost": 4,
                        "result_asset_id": None,
                        "error": None,
                        "created_at": "2026-12-26T18:10:00Z",
                        "updated_at": "2026-12-26T18:10:00Z",
                    }
                }
            },
        },
        **ASYNC_JOB_ENQUEUE_ERROR_RESPONSES,
        **ERROR_429_RATE_LIMITED,
        **ERROR_502_503_504_UPSTREAM,
    },
)
async def enqueue_image_job(
    project_id: str,
    body: Annotated[
        GenerateImageJobRequest,
        Body(
            openapi_examples={
                "nano_banana_widescreen": {
                    "summary": "Google Nano Banana 16:9 YouTube thumbnail / keyframe",
                    "description": "Generates a 16:9 scene keyframe via Google Gemini `gemini-2.5-flash-image` (4 credits).",
                    "value": {
                        "provider": "nano_banana",
                        "model_id": "gemini-2.5-flash-image",
                        "prompt": "Cinematic wide shot of a sunlit creator desk overlooking Tokyo at golden hour, warm 35mm film look",
                        "aspect_ratio": "16:9",
                        "quality": "high",
                    },
                },
                "openai_high_detail_square": {
                    "summary": "OpenAI ChatGPT Image (`gpt-image-1`) high-detail square cover",
                    "description": "Generates a 1:1 album/podcast cover via OpenAI `gpt-image-1` (6 credits).",
                    "value": {
                        "provider": "openai",
                        "model_id": "gpt-image-1",
                        "prompt": "Minimalist geometric podcast cover art in warm ivory, charcoal, and burnt sienna typography-free composition",
                        "aspect_ratio": "1:1",
                        "quality": "high",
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
    """Enqueue an async image generation job (Nano Banana or OpenAI)."""
    return request.app.state.image_service.enqueue_generate(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
