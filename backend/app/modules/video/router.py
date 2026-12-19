"""FastAPI router for the Video Studio webapp screen."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Request, status

from app.core.auth import get_current_user_id
from app.core.jobs import GenerationJob
from app.modules.video.schemas import GenerateVideoJobRequest

router = APIRouter(tags=["video"])


@router.post(
    "/projects/{project_id}/videos/jobs",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_video_job(
    project_id: str,
    body: GenerateVideoJobRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> GenerationJob:
    """Enqueue an async video generation job (Google Veo, with optional image-to-video)."""
    return request.app.state.video_service.enqueue_generate(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
