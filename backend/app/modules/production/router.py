"""FastAPI routes for the unified end-to-end Video Production pipeline."""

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
from app.modules.production.schemas import CreateProductionJobRequest

router = APIRouter(tags=["production"])


@router.post(
    "/projects/{project_id}/productions/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=GenerationJob,
    summary="Enqueue End-to-End Video Production Job (TTS + Music + Images + Video Clips + Stitch)",
    responses={
        202: {
            "description": "End-to-end multi-stage video production job queued and credits reserved.",
            "content": {
                "application/json": {
                    "example": {
                        "id": "job_prod81f2a90c",
                        "project_id": "launch-trailer",
                        "user_id": "dev-user",
                        "modality": "production",
                        "provider": "production_pipeline",
                        "model_id": "gemini-omni-1.2-flash",
                        "status": "queued",
                        "credits_reserved": 132,
                        "idempotency_key": "prod-idem-001",
                        "asset_id": None,
                        "asset_url": None,
                        "error": None,
                        "metadata": {
                            "production_name": "studio_day_to_night_reel",
                            "expected_timeline_seconds": 15.5,
                            "current_stage": "queued",
                        },
                        "created_at": "2026-12-29T20:00:00Z",
                        "updated_at": "2026-12-29T20:00:00Z",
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
async def create_production_job(
    project_id: str,
    body: Annotated[
        CreateProductionJobRequest,
        Body(
            openapi_examples={
                "full_production": {
                    "summary": "Full 5-stage production (Voiceover + Music + Chained Keyframes + Gemini Omni Clips + Crossfade Stitch)",
                    "value": {
                        "production_name": "studio_day_to_night_reel",
                        "aspect_ratio": "16:9",
                        "tts": {
                            "enabled": True,
                            "model_id": "eleven_v4",
                            "language_code": "en",
                            "text": "[warm, cinematic] Every creative project begins on an empty morning desk—and evolves frame by frame into a glowing midnight studio.",
                        },
                        "music": {
                            "enabled": True,
                            "model_id": "music_v2_5",
                            "prompt": "Warm ambient electronic underscore with gentle acoustic piano and subtle pulsing synth",
                            "force_instrumental": True,
                        },
                        "images": {
                            "enabled": True,
                            "provider": "nano_banana",
                            "mode": "chained_series",
                            "steps": [
                                {
                                    "id": "morning",
                                    "prompt": "Minimalist oak creator desk bathed in cool early morning sunlight",
                                },
                                {
                                    "id": "setup",
                                    "prompt": "Same oak desk and camera angle with sleek open laptop, studio monitors, and warm brass lamp",
                                },
                                {
                                    "id": "night",
                                    "prompt": "Same oak desk setup at night with starry skyline outside and warm amber lamp glow",
                                },
                            ],
                        },
                        "videos": {
                            "provider": "veo",
                            "model_id": "gemini-omni-1.2-flash",
                            "resolution": "720p",
                            "chain_last_frame": False,
                            "clips": [
                                {
                                    "name": "morning_to_setup",
                                    "prompt": "Smooth cinematic dolly-in as morning sunlight transitions into the full afternoon desk setup",
                                    "start_image": "@image:morning",
                                    "end_image": "@image:setup",
                                    "duration_seconds": 8,
                                },
                                {
                                    "name": "setup_to_night",
                                    "prompt": "Seamless day-to-night studio time-lapse as daylight fades into warm lamp glow",
                                    "start_image": "@image:setup",
                                    "end_image": "@image:night",
                                    "duration_seconds": 8,
                                },
                            ],
                        },
                        "stitch": {
                            "enabled": True,
                            "mode": "auto",
                            "crossfade_seconds": 0.5,
                            "transition": "fade",
                            "voiceover_volume": 1.0,
                            "music_volume": 0.22,
                            "music_fade_out_seconds": 1.5,
                        },
                    },
                },
                "chained_last_frame_production": {
                    "summary": "Continuous last-frame chained video clips + voiceover without pre-generated keyframes",
                    "value": {
                        "production_name": "atrium_flythrough",
                        "aspect_ratio": "16:9",
                        "tts": {
                            "enabled": True,
                            "text": "Step inside the sunlit glass atrium and soar out toward the golden skyline.",
                        },
                        "videos": {
                            "model_id": "gemini-omni-1.2-flash",
                            "chain_last_frame": True,
                            "clips": [
                                {
                                    "name": "atrium_entry",
                                    "prompt": "Smooth FPV drone shot entering a sunlit glass atrium filled with suspended tropical plants",
                                    "duration_seconds": 8,
                                },
                                {
                                    "name": "rooftop_exit",
                                    "prompt": "Continuing smoothly upward past an indoor waterfall onto a sunset rooftop terrace",
                                    "duration_seconds": 8,
                                },
                            ],
                        },
                        "stitch": {"enabled": True, "crossfade_seconds": 0.0},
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
    x_debug_log: str | None = Header(
        default=None,
        alias="X-Debug-Log",
        description="Set to `1` to force full request/response and outbound provider telemetry logging.",
    ),
) -> GenerationJob:
    """Enqueue an asynchronous end-to-end video production job (`202 Accepted`).

    Poll `GET /api/v1/jobs/{job_id}` to inspect live per-stage progress under `job.metadata.stages`
    (`tts`, `music`, `images`, `videos`, `stitch`) and retrieve the final stitched master `.mp4`
    (`job.asset_id` / `job.asset_url`) once `status == "completed"`.
    """
    del x_debug_log  # Handled by telemetry middleware
    return request.app.state.production_service.enqueue_production(
        project_id=project_id,
        user_id=user_id,
        req=body,
        idempotency_key=idempotency_key,
    )
