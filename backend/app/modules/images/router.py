"""FastAPI router for the Image Studio webapp screen."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Request, status

from app.core.auth import get_current_user_id
from app.core.jobs import GenerationJob
from app.modules.images.schemas import GenerateImageJobRequest

router = APIRouter(tags=["images"])


@router.post(
    "/projects/{project_id}/images/jobs",
    response_model=GenerationJob,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_image_job(
    project_id: str,
    body: GenerateImageJobRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> GenerationJob:
    """Enqueue an async image generation job (Nano Banana or OpenAI)."""
    return request.app.state.image_service.enqueue_generate(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
