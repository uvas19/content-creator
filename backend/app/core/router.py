"""Shared platform endpoints: OpenAPI spec, model catalog, credits, jobs, assets, and telemetry debug logs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.core.assets import AssetKind, MediaAsset
from app.core.auth import get_current_user_id
from app.core.catalog import ModelDescriptor
from app.core.errors import ERROR_404_NOT_FOUND, ErrorCode, GenerationError
from app.core.jobs import GenerationJob, Modality
from app.core.telemetry import LoggingConfigDTO, TelemetryLogEntry

router = APIRouter(tags=["platform"])


class CreditBalanceDTO(BaseModel):
    """Current available credit balance for the acting user."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "user_id": "dev-user",
                "balance": 1000,
            }
        }
    )

    user_id: str = Field(..., description="Acting user ID resolved from X-User-Id.")
    balance: int = Field(..., description="Remaining spendable credits.")


class UpdateLoggingConfigRequest(BaseModel):
    """Partial or full runtime update for inbound API and outbound provider logging toggles."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "log_api_requests": True,
                "log_outbound_providers": True,
            }
        }
    )

    log_api_requests: bool | None = Field(
        default=None,
        description="Enable or disable inbound frontend-to-backend HTTP request/response logging.",
    )
    log_outbound_providers: bool | None = Field(
        default=None,
        description="Enable or disable outbound ElevenLabs, Google Gemini/Veo, and OpenAI call logging.",
    )


@router.get(
    "/openapi.json",
    summary="Get OpenAPI 3.1 Swagger Specification",
    response_class=JSONResponse,
    responses={
        200: {
            "description": (
                "Complete OpenAPI 3.1 JSON specification covering all platform, speech, music, "
                "image, video, and telemetry endpoints with examples and normalized error codes."
            ),
            "content": {
                "application/json": {
                    "example": {
                        "openapi": "3.1.0",
                        "info": {
                            "title": "Content Creator Media API",
                            "summary": "Multi-modal AI Voiceover, Music, Image, and Video Generation API",
                            "version": "1.0.0",
                        },
                        "paths": {
                            "/api/v1/openapi.json": {},
                            "/api/v1/models": {},
                            "/api/v1/projects/{project_id}/speech/jobs": {},
                            "/api/v1/projects/{project_id}/music/jobs": {},
                            "/api/v1/projects/{project_id}/images/jobs": {},
                            "/api/v1/projects/{project_id}/videos/jobs": {},
                        },
                        "components": {"schemas": {}, "securitySchemes": {}},
                    }
                }
            },
        }
    },
)
async def get_openapi_spec(request: Request) -> dict[str, Any]:
    """Return the full OpenAPI 3.1 / Swagger JSON schema under `/api/v1/openapi.json`."""
    return request.app.openapi()


@router.get(
    "/models",
    summary="List Registered AI Models & Capabilities",
    response_model=list[ModelDescriptor],
)
async def list_models(
    request: Request,
    modality: str | None = Query(
        default=None,
        description="Optional modality filter: `speech`, `music`, `image`, or `video`.",
        examples=["speech"],
    ),
) -> list[ModelDescriptor]:
    """Return available models, configuration readiness, credit costs, and capabilities across all modalities."""
    return request.app.state.catalog.list(modality=modality)


@router.get(
    "/credits",
    summary="Get User Credit Balance",
    response_model=CreditBalanceDTO,
)
async def get_credits(
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> CreditBalanceDTO:
    """Return the acting user's current available credit balance."""
    return CreditBalanceDTO(
        user_id=user_id,
        balance=request.app.state.credits.get_balance(user_id),
    )


@router.get(
    "/jobs/{job_id}",
    summary="Get Async Generation Job Status",
    response_model=GenerationJob,
    responses=ERROR_404_NOT_FOUND,
)
async def get_job(
    job_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> GenerationJob:
    """Poll lifecycle status (`queued`, `running`, `succeeded`, `failed`) for any media generation job."""
    return request.app.state.jobs.get(job_id, user_id=user_id)


@router.get(
    "/projects/{project_id}/jobs",
    summary="List Project Generation Jobs",
    response_model=list[GenerationJob],
)
async def list_project_jobs(
    project_id: str,
    request: Request,
    modality: Modality | None = Query(
        default=None,
        description="Optional modality filter (`speech`, `music`, `image`, `video`).",
    ),
    user_id: str = Depends(get_current_user_id),
) -> list[GenerationJob]:
    """List generation jobs for a project, newest first, optionally filtered by modality."""
    return request.app.state.jobs.list_for_project(
        project_id,
        user_id=user_id,
        modality=modality,
    )


@router.get(
    "/projects/{project_id}/assets",
    summary="List Project Media Assets",
    response_model=list[MediaAsset],
)
async def list_project_assets(
    project_id: str,
    request: Request,
    kind: AssetKind | None = Query(
        default=None,
        description="Optional asset kind filter (`audio`, `image`, `video`).",
    ),
    user_id: str = Depends(get_current_user_id),
) -> list[MediaAsset]:
    """List generated media assets for a project (shared across Voiceover, Music, Image, and Video studios)."""
    return request.app.state.assets.list_for_project(
        project_id,
        user_id=user_id,
        kind=kind,
    )


@router.get(
    "/assets/{asset_id}",
    summary="Get Media Asset Metadata",
    response_model=MediaAsset,
    responses=ERROR_404_NOT_FOUND,
)
async def get_asset(
    asset_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> MediaAsset:
    """Fetch metadata and download URL for a single generated media asset."""
    return request.app.state.assets.get(asset_id, user_id=user_id)


@router.get(
    "/assets/{asset_id}/content",
    summary="Download Raw Media Asset Bytes",
    response_class=Response,
    responses={
        200: {
            "description": "Raw binary media stream (MP3/WAV/Opus audio, PNG image, or MP4 video).",
            "content": {
                "audio/mpeg": {"schema": {"type": "string", "format": "binary"}},
                "image/png": {"schema": {"type": "string", "format": "binary"}},
                "video/mp4": {"schema": {"type": "string", "format": "binary"}},
            },
        },
        **ERROR_404_NOT_FOUND,
    },
)
async def download_asset_content(
    asset_id: str,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> Response:
    """Stream/serve generated asset bytes in local dev (in production, redirect to a signed S3/GCS URL)."""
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


@router.get(
    "/debug/logging",
    summary="Get Runtime Telemetry Logging Config",
    response_model=LoggingConfigDTO,
    tags=["telemetry"],
)
async def get_logging_config(request: Request) -> LoggingConfigDTO:
    """Inspect current runtime toggle state for inbound API and outbound provider logging."""
    return request.app.state.telemetry.get_config()


@router.put(
    "/debug/logging",
    summary="Update Runtime Telemetry Logging Config",
    response_model=LoggingConfigDTO,
    tags=["telemetry"],
)
async def update_logging_config(
    body: UpdateLoggingConfigRequest,
    request: Request,
) -> LoggingConfigDTO:
    """Toggle inbound API request/response and outbound provider logging at runtime."""
    return request.app.state.telemetry.update_config(
        log_api_requests=body.log_api_requests,
        log_outbound_providers=body.log_outbound_providers,
    )


@router.get(
    "/debug/logs",
    summary="List Captured API & Outbound Provider Logs",
    response_model=list[TelemetryLogEntry],
    tags=["telemetry"],
)
async def list_telemetry_logs(
    request: Request,
    limit: int = Query(
        default=80,
        ge=1,
        le=150,
        description="Maximum number of recent log entries to return (newest first).",
    ),
) -> list[TelemetryLogEntry]:
    """Return recent sanitized inbound API and outbound ElevenLabs/Google/OpenAI log entries."""
    return request.app.state.telemetry.list_entries(limit=limit)


@router.delete(
    "/debug/logs",
    summary="Clear Telemetry Log Buffer",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["telemetry"],
)
async def clear_telemetry_logs(request: Request) -> Response:
    """Clear the in-memory telemetry log ring buffer."""
    request.app.state.telemetry.clear()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
