"""Shared platform endpoints: model catalog, credits, jobs, assets, and telemetry debug logs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, Response, status
from pydantic import BaseModel

from app.core.assets import AssetKind, MediaAsset
from app.core.auth import get_current_user_id
from app.core.catalog import ModelDescriptor
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import GenerationJob, Modality
from app.core.telemetry import LoggingConfigDTO, TelemetryLogEntry

router = APIRouter(tags=["platform"])


class UpdateLoggingConfigRequest(BaseModel):
    log_api_requests: bool | None = None
    log_outbound_providers: bool | None = None


@router.get("/models", response_model=list[ModelDescriptor])
async def list_models(
    request: Request,
    modality: str | None = Query(default=None, description="Filter by speech, music, image, or video."),
) -> list[ModelDescriptor]:
    """Return available models and capabilities across all modalities for webapp pickers."""
    return request.app.state.catalog.list(modality=modality)


@router.get("/credits")
async def get_credits(
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> dict[str, int | str]:
    """Return the acting user's current available credit balance."""
    return {
        "user_id": user_id,
        "balance": request.app.state.credits.get_balance(user_id),
    }


@router.get("/jobs/{job_id}", response_model=GenerationJob)
async def get_job(
    job_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> GenerationJob:
    """Poll status for any speech, music, image, or video generation job."""
    return request.app.state.jobs.get(job_id, user_id=user_id)


@router.get("/projects/{project_id}/jobs", response_model=list[GenerationJob])
async def list_project_jobs(
    project_id: str,
    request: Request,
    modality: Modality | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
) -> list[GenerationJob]:
    """List generation jobs for a project, optionally filtered by modality."""
    return request.app.state.jobs.list_for_project(
        project_id,
        user_id=user_id,
        modality=modality,
    )


@router.get("/projects/{project_id}/assets", response_model=list[MediaAsset])
async def list_project_assets(
    project_id: str,
    request: Request,
    kind: AssetKind | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
) -> list[MediaAsset]:
    """List generated media assets for a project (shared across all webapp screens)."""
    return request.app.state.assets.list_for_project(
        project_id,
        user_id=user_id,
        kind=kind,
    )


@router.get("/assets/{asset_id}", response_model=MediaAsset)
async def get_asset(
    asset_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> MediaAsset:
    """Fetch metadata for a single generated asset."""
    return request.app.state.assets.get(asset_id, user_id=user_id)


@router.get("/assets/{asset_id}/content")
async def download_asset_content(
    asset_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> Response:
    """Stream/serve asset bytes in local dev (in production, redirect to signed S3/GCS URL)."""
    asset = request.app.state.assets.get(asset_id, user_id=user_id)
    try:
        payload = await request.app.state.storage.get_bytes(asset.storage_key)
    except FileNotFoundError as exc:
        raise GenerationError(
            ErrorCode.NOT_FOUND,
            f"Stored content for asset '{asset_id}' is missing.",
            http_status=404,
        ) from exc
    return Response(content=payload, media_type=asset.mime_type)


@router.get("/debug/logging", response_model=LoggingConfigDTO, tags=["telemetry"])
async def get_logging_config(request: Request) -> LoggingConfigDTO:
    """Inspect current runtime toggle state for inbound API and outbound provider logging."""
    return request.app.state.telemetry.get_config()


@router.put("/debug/logging", response_model=LoggingConfigDTO, tags=["telemetry"])
async def update_logging_config(
    body: UpdateLoggingConfigRequest,
    request: Request,
) -> LoggingConfigDTO:
    """Toggle inbound API request/response and outbound provider logging at runtime."""
    return request.app.state.telemetry.update_config(
        log_api_requests=body.log_api_requests,
        log_outbound_providers=body.log_outbound_providers,
    )


@router.get("/debug/logs", response_model=list[TelemetryLogEntry], tags=["telemetry"])
async def list_telemetry_logs(
    request: Request,
    limit: int = Query(default=80, ge=1, le=150),
) -> list[TelemetryLogEntry]:
    """Return recent inbound API and outbound ElevenLabs/Google/OpenAI log entries."""
    return request.app.state.telemetry.list_entries(limit=limit)


@router.delete("/debug/logs", status_code=status.HTTP_204_NO_CONTENT, tags=["telemetry"])
async def clear_telemetry_logs(request: Request) -> Response:
    """Clear the in-memory telemetry log ring buffer."""
    request.app.state.telemetry.clear()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
