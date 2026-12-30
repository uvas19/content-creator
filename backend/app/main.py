"""FastAPI application factory wiring core platform services, telemetry, and media modules."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from app.config import Settings
from app.core.assets import InMemoryAssetRepository
from app.core.billing import CreditLedger
from app.core.catalog import ModelCatalog, ModelDescriptor
from app.core.errors import GenerationError
from app.core.jobs import JobManager, Modality
from app.core.openapi_spec import attach_custom_openapi
from app.core.router import router as platform_router
from app.core.storage import LocalStorageBackend, StorageBackend
from app.core.telemetry import (
    TelemetryLogEntry,
    TelemetryLogStore,
    create_logged_http_client,
    debug_log_var,
    parse_and_sanitize_bytes,
    redact_headers,
    request_id_var,
    sanitize_url,
)
from app.modules.elevenlabs_proxy.router import router as elevenlabs_proxy_router
from app.modules.elevenlabs_proxy.service import ElevenLabsProxyService
from app.modules.images.providers.base import ImageProvider
from app.modules.images.providers.nano_banana import NanoBananaImageProvider
from app.modules.images.providers.openai import OpenAIImageProvider
from app.modules.images.router import router as images_router
from app.modules.images.service import ImageService
from app.modules.music.providers.base import MusicProvider
from app.modules.music.providers.elevenlabs import ElevenLabsMusicProvider
from app.modules.music.router import router as music_router
from app.modules.music.service import MusicService
from app.modules.production.router import router as production_router
from app.modules.production.service import ProductionService
from app.modules.speech.providers.base import SpeechProvider
from app.modules.speech.providers.elevenlabs import ElevenLabsSpeechProvider
from app.modules.speech.router import router as speech_router
from app.modules.speech.service import SpeechService
from app.modules.video.providers.base import VideoProvider
from app.modules.video.providers.veo import VeoVideoProvider
from app.modules.video.router import router as video_router
from app.modules.video.service import VideoService


def create_app(
    settings: Settings | None = None,
    *,
    storage: StorageBackend | None = None,
    telemetry: TelemetryLogStore | None = None,
    music_providers: dict[str, MusicProvider] | None = None,
    speech_providers: dict[str, SpeechProvider] | None = None,
    image_providers: dict[str, ImageProvider] | None = None,
    video_providers: dict[str, VideoProvider] | None = None,
    elevenlabs_proxy_service: ElevenLabsProxyService | None = None,
) -> FastAPI:
    """Create and wire the multi-module FastAPI backend application."""
    cfg = settings or Settings()

    telemetry_store = telemetry or TelemetryLogStore(
        log_api_requests=cfg.log_api_requests,
        log_outbound_providers=cfg.log_outbound_providers,
    )

    resolved_storage: StorageBackend = storage or LocalStorageBackend(
        cfg.storage_dir,
        api_prefix=cfg.api_prefix,
    )
    assets_repo = InMemoryAssetRepository()
    credits_ledger = CreditLedger(default_balance=cfg.default_user_credits)
    job_manager = JobManager(
        credits=credits_ledger,
        concurrency_limits={
            Modality.IMAGE: cfg.max_concurrent_image_jobs,
            Modality.MUSIC: cfg.max_concurrent_music_jobs,
            Modality.SPEECH: cfg.max_concurrent_speech_jobs,
            Modality.VIDEO: cfg.max_concurrent_video_jobs,
        },
    )

    # Managed outbound HTTP clients wrapped with LoggingAsyncTransport for ElevenLabs, Google, and OpenAI
    managed_http_clients: list[httpx.AsyncClient] = []

    def _new_logged_client(
        provider: str,
        *,
        timeout: float,
        follow_redirects: bool = False,
    ) -> httpx.AsyncClient:
        client = create_logged_http_client(
            provider=provider,
            store=telemetry_store,
            timeout=timeout,
            follow_redirects=follow_redirects,
        )
        managed_http_clients.append(client)
        return client

    resolved_music_providers: dict[str, MusicProvider] = music_providers or {
        "elevenlabs": ElevenLabsMusicProvider(
            api_key=cfg.elevenlabs_api_key,
            default_model_id=cfg.elevenlabs_music_model,
            timeout_seconds=cfg.elevenlabs_timeout_seconds,
            httpx_client=_new_logged_client(
                "elevenlabs_music",
                timeout=cfg.elevenlabs_timeout_seconds,
            ),
        ),
    }

    pinned_voices: dict[str, str] = {}
    if cfg.elevenlabs_voice_id_en:
        pinned_voices["en"] = cfg.elevenlabs_voice_id_en
    if cfg.elevenlabs_voice_id_hi:
        pinned_voices["hi"] = cfg.elevenlabs_voice_id_hi

    resolved_speech_providers: dict[str, SpeechProvider] = speech_providers or {
        "elevenlabs": ElevenLabsSpeechProvider(
            api_key=cfg.elevenlabs_api_key,
            default_model_id=cfg.elevenlabs_tts_model,
            pinned_voice_ids=pinned_voices,
            timeout_seconds=cfg.provider_timeout_seconds,
            httpx_client=_new_logged_client(
                "elevenlabs_speech",
                timeout=cfg.provider_timeout_seconds,
            ),
        ),
    }
    resolved_image_providers: dict[str, ImageProvider] = image_providers or {
        "nano_banana": NanoBananaImageProvider(
            api_key=cfg.gemini_api_key,
            default_model_id=cfg.nano_banana_model,
            timeout_seconds=cfg.provider_timeout_seconds,
            http_client=_new_logged_client(
                "google_nano_banana",
                timeout=cfg.provider_timeout_seconds,
            ),
        ),
        "openai": OpenAIImageProvider(
            api_key=cfg.openai_api_key,
            default_model_id=cfg.openai_image_model,
            timeout_seconds=cfg.provider_timeout_seconds,
            http_client=_new_logged_client(
                "openai",
                timeout=cfg.provider_timeout_seconds,
            ),
        ),
    }
    resolved_video_providers: dict[str, VideoProvider] = video_providers or {
        "veo": VeoVideoProvider(
            api_key=cfg.gemini_api_key,
            default_model_id=cfg.veo_model,
            poll_interval_seconds=cfg.veo_poll_interval_seconds,
            max_poll_seconds=cfg.veo_max_poll_seconds,
            timeout_seconds=cfg.veo_timeout_seconds,
            http_client=_new_logged_client(
                "google_veo",
                timeout=cfg.veo_timeout_seconds,
                follow_redirects=True,
            ),
        ),
    }

    catalog = ModelCatalog()
    for name, provider in resolved_music_providers.items():
        catalog.register(
            ModelDescriptor(
                modality="music",
                provider=name,
                model_id=provider.default_model_id,
                display_name="ElevenLabs Music v2.5" if name == "elevenlabs" else name.title(),
                configured=provider.is_configured,
                credit_cost=15,
                capabilities={
                    "composition_plans": True,
                    "force_instrumental": True,
                    "min_duration_ms": 3_000,
                    "max_duration_ms": 600_000,
                    "output_formats": ["auto", "mp3_48000_192", "mp3_48000_320", "pcm_48000"],
                },
            )
        )
    for name, provider in resolved_speech_providers.items():
        catalog.register(
            ModelDescriptor(
                modality="speech",
                provider=name,
                model_id=provider.default_model_id,
                display_name="ElevenLabs Eleven v4 (TTS)" if name == "elevenlabs" else name.title(),
                configured=provider.is_configured,
                credit_cost=2,
                capabilities={
                    "models": [
                        "eleven_v4",
                        "eleven_v4_turbo",
                        "eleven_multilingual_v2",
                        "eleven_flash_v2_5",
                    ],
                    "max_characters": 100_000,
                    "audio_tags": True,
                    "clone_strength": True,
                    "supported_languages_count": 90,
                    "voice_settings": True,
                    "output_formats": [
                        "mp3_44100_128",
                        "mp3_44100_192",
                        "wav_44100",
                        "pcm_44100",
                        "opus_48000_128",
                    ],
                },
            )
        )
    for name, provider in resolved_image_providers.items():
        display = (
            "Nano Banana (Gemini Image)"
            if name == "nano_banana"
            else ("ChatGPT Image (OpenAI)" if name == "openai" else name.title())
        )
        catalog.register(
            ModelDescriptor(
                modality="image",
                provider=name,
                model_id=provider.default_model_id,
                display_name=display,
                configured=provider.is_configured,
                credit_cost=provider.credit_cost,
                capabilities={
                    "aspect_ratios": ["1:1", "16:9", "9:16", "4:3", "3:4"],
                    "qualities": ["standard", "high"],
                },
            )
        )
    for name, provider in resolved_video_providers.items():
        catalog.register(
            ModelDescriptor(
                modality="video",
                provider=name,
                model_id=provider.default_model_id,
                display_name="Gemini Omni 1.2 Flash" if name == "veo" else name.title(),
                configured=provider.is_configured,
                credit_cost=provider.credit_cost,
                capabilities={
                    "aspect_ratios": ["16:9", "9:16"],
                    "duration_seconds": [4, 8, 15],
                    "image_to_video": True,
                },
            )
        )

    music_service = MusicService(
        providers=resolved_music_providers,
        storage=resolved_storage,
        assets=assets_repo,
        jobs=job_manager,
    )
    speech_service = SpeechService(
        providers=resolved_speech_providers,
        storage=resolved_storage,
        assets=assets_repo,
        jobs=job_manager,
    )
    image_service = ImageService(
        providers=resolved_image_providers,
        storage=resolved_storage,
        assets=assets_repo,
        jobs=job_manager,
    )
    video_service = VideoService(
        providers=resolved_video_providers,
        storage=resolved_storage,
        assets=assets_repo,
        jobs=job_manager,
    )
    production_service = ProductionService(
        speech_providers=resolved_speech_providers,
        music_providers=resolved_music_providers,
        image_providers=resolved_image_providers,
        video_providers=resolved_video_providers,
        storage=resolved_storage,
        assets=assets_repo,
        jobs=job_manager,
    )
    resolved_elevenlabs_proxy = elevenlabs_proxy_service or ElevenLabsProxyService(
        api_key=cfg.elevenlabs_api_key,
        base_url=cfg.elevenlabs_base_url,
        http_client=_new_logged_client(
            "elevenlabs_proxy",
            timeout=cfg.elevenlabs_timeout_seconds,
        ),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await job_manager.shutdown()
            for client in managed_http_clients:
                await client.aclose()

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-Id",
            "song-id",
            "request-id",
            "history-item-id",
            "character-cost",
        ],
    )

    api_prefix_clean = cfg.api_prefix.rstrip("/")
    debug_prefix = f"{api_prefix_clean}/debug/"
    docs_paths = {
        "/openapi.json",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
        f"{api_prefix_clean}/openapi.json",
        f"{api_prefix_clean}/docs",
        f"{api_prefix_clean}/redoc",
    }

    @app.middleware("http")
    async def _telemetry_logging_middleware(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        req_id = request.headers.get("x-request-id") or f"req_{uuid4().hex[:10]}"
        header_debug = request.headers.get("x-debug-log", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

        req_token = request_id_var.set(req_id)
        dbg_token = debug_log_var.set(header_debug)
        try:
            is_excluded_endpoint = (
                request.url.path.startswith(debug_prefix)
                or (request.url.path in docs_paths and not header_debug)
            )
            if is_excluded_endpoint or not telemetry_store.should_log_inbound():
                response = await call_next(request)
                response.headers["X-Request-Id"] = req_id
                return response

            raw_req_body = await request.body()
            req_body = parse_and_sanitize_bytes(
                raw_req_body,
                request.headers.get("content-type", ""),
            )
            req_headers = redact_headers(request.headers, keep_only_interesting=True)

            started = time.perf_counter()
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - started) * 1000

            resp_ct = response.headers.get("content-type", "")
            is_binary_download = request.url.path.endswith("/content") or resp_ct.startswith(
                ("audio/", "video/", "image/", "application/octet-stream", "multipart/")
            )

            if is_binary_download:
                size_hint = response.headers.get("content-length", "streamed")
                telemetry_store.record(
                    TelemetryLogEntry(
                        direction="inbound_api",
                        method=request.method,
                        url=sanitize_url(
                            f"{request.url.path}"
                            + (f"?{request.url.query}" if request.url.query else "")
                        ),
                        status_code=response.status_code,
                        duration_ms=round(elapsed_ms, 2),
                        request_id=req_id,
                        request_headers=req_headers,
                        request_body=req_body,
                        response_headers=redact_headers(
                            response.headers, keep_only_interesting=True
                        ),
                        response_body=f"<binary {resp_ct or 'media'}, length={size_hint}>",
                    )
                )
                response.headers["X-Request-Id"] = req_id
                return response

            resp_chunks = [chunk async for chunk in response.body_iterator]  # type: ignore[attr-defined]
            raw_resp_body = b"".join(resp_chunks)
            telemetry_store.record(
                TelemetryLogEntry(
                    direction="inbound_api",
                    method=request.method,
                    url=sanitize_url(
                        f"{request.url.path}"
                        + (f"?{request.url.query}" if request.url.query else "")
                    ),
                    status_code=response.status_code,
                    duration_ms=round(elapsed_ms, 2),
                    request_id=req_id,
                    request_headers=req_headers,
                    request_body=req_body,
                    response_headers=redact_headers(
                        response.headers, keep_only_interesting=True
                    ),
                    response_body=parse_and_sanitize_bytes(raw_resp_body, resp_ct),
                )
            )
            rebuilt = Response(
                content=raw_resp_body,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
            )
            rebuilt.headers["X-Request-Id"] = req_id
            return rebuilt
        finally:
            debug_log_var.reset(dbg_token)
            request_id_var.reset(req_token)

    @app.exception_handler(GenerationError)
    async def _generation_error_handler(_request: Request, exc: GenerationError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content={"error": exc.to_dict()})

    app.state.settings = cfg
    app.state.telemetry = telemetry_store
    app.state.storage = resolved_storage
    app.state.assets = assets_repo
    app.state.credits = credits_ledger
    app.state.jobs = job_manager
    app.state.catalog = catalog
    app.state.music_service = music_service
    app.state.speech_service = speech_service
    app.state.image_service = image_service
    app.state.video_service = video_service
    app.state.production_service = production_service
    app.state.elevenlabs_proxy_service = resolved_elevenlabs_proxy

    class HealthStatusDTO(BaseModel):
        """Liveness health check payload."""

        model_config = ConfigDict(json_schema_extra={"example": {"status": "ok"}})
        status: str

    @app.get(
        "/health",
        summary="Service Health Check",
        response_model=HealthStatusDTO,
        tags=["platform"],
    )
    async def health() -> HealthStatusDTO:
        """Verify that the FastAPI process is up and accepting requests."""
        return HealthStatusDTO(status="ok")

    @app.get(f"{api_prefix_clean}/docs", include_in_schema=False)
    async def prefixed_swagger_ui() -> HTMLResponse:
        """Serve interactive Swagger UI under `/api/v1/docs` (works behind `/api` reverse proxies)."""
        return get_swagger_ui_html(
            openapi_url=f"{api_prefix_clean}/openapi.json",
            title=f"{cfg.app_name} — Swagger UI",
        )

    @app.get(f"{api_prefix_clean}/redoc", include_in_schema=False)
    async def prefixed_redoc_ui() -> HTMLResponse:
        """Serve ReDoc API reference under `/api/v1/redoc` (works behind `/api` reverse proxies)."""
        return get_redoc_html(
            openapi_url=f"{api_prefix_clean}/openapi.json",
            title=f"{cfg.app_name} — ReDoc",
        )

    app.include_router(platform_router, prefix=cfg.api_prefix)
    app.include_router(music_router, prefix=cfg.api_prefix)
    app.include_router(speech_router, prefix=cfg.api_prefix)
    app.include_router(images_router, prefix=cfg.api_prefix)
    app.include_router(video_router, prefix=cfg.api_prefix)
    app.include_router(production_router, prefix=cfg.api_prefix)
    app.include_router(elevenlabs_proxy_router, prefix=cfg.api_prefix)

    attach_custom_openapi(app, title=cfg.app_name, version="1.0.0")

    return app


app = create_app()
