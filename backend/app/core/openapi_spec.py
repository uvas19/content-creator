"""OpenAPI 3.1 / Swagger specification builder with rich metadata, headers, and error catalog."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

OPENAPI_TAGS: list[dict[str, Any]] = [
    {
        "name": "platform",
        "description": (
            "Shared platform endpoints for model discovery, user credit balances, "
            "unified async generation job polling, media asset library, and OpenAPI schema download."
        ),
    },
    {
        "name": "speech",
        "description": (
            "ElevenLabs **Eleven v4 (`eleven_v4`)** & **Eleven v4 Turbo (`eleven_v4_turbo`)** "
            "Text-to-Speech module with dedicated English (`en`) and Hindi (`hi`) voice profiles, "
            "custom Voice ID lookup, and expressive inline `[audio tags]`."
        ),
    },
    {
        "name": "music",
        "description": (
            "ElevenLabs **Music v2.5 (`music_v2_5`)** background score module supporting starter presets, "
            "free 0-credit multi-section composition plan drafting, and async audio composition."
        ),
    },
    {
        "name": "images",
        "description": (
            "Multi-provider image generation module supporting **Google Nano Banana (`gemini-2.5-flash-image`)** "
            "and **OpenAI ChatGPT Image (`gpt-image-1`)**."
        ),
    },
    {
        "name": "video",
        "description": (
            "**Google Gemini Omni 1.2 Flash (`gemini-omni-1.2-flash`)** async video generation module "
            "(via `/v1beta/interactions`) supporting text-to-video and cross-module image-to-video animation "
            "via `reference_image_asset_id`."
        ),
    },
    {
        "name": "production",
        "description": (
            "**Unified End-to-End Video Production Pipeline** (`POST /api/v1/projects/{project_id}/productions/jobs`) "
            "orchestrating ElevenLabs TTS voiceover, ElevenLabs Music score, chained or independent keyframe images, "
            "Gemini Omni 1.2 Flash video clips (`@image:*` & last-frame chaining), and `ffmpeg` master stitching/mixing."
        ),
    },
    {
        "name": "elevenlabs-proxy",
        "description": (
            "Direct 1:1 pass-through proxy for **ElevenLabs Music** (`/v1/music`, `/v1/music/stream`, "
            "`/v1/music/detailed`, `/v1/music/plan`) and **ElevenLabs Text-to-Speech** "
            "(`/v1/text-to-speech/{voice_id}`, `/stream`, `/with-timestamps`) accepting the exact "
            "upstream ElevenLabs request payloads and query parameters while injecting `ELEVENLABS_API_KEY` server-side. "
            "Compatible as an ElevenLabs SDK `base_url` (`/api/v1/proxy/elevenlabs`)."
        ),
    },
    {
        "name": "telemetry",
        "description": (
            "Runtime request/response logging toggle and sanitized call inspector for inbound API "
            "calls and outbound ElevenLabs, Google, and OpenAI HTTP requests."
        ),
    },
]

OPENAPI_DESCRIPTION = """
Multi-modal AI media creation backend powering **Atelier Content Creator Studio** (Voiceover Studio, Music Studio, Image Studio, Video Studio, and the shared Project Asset Library).

### Common Request & Response Headers
| Header | Direction | Description |
| --- | --- | --- |
| `X-User-Id` | Request | Acting user identifier scoping credits, jobs, and assets (defaults to `dev-user` locally). |
| `Idempotency-Key` | Request | Optional unique key on `POST .../jobs` endpoints preventing duplicate job creation & double-billing on retries. |
| `xi-api-key` | Request | Optional fallback ElevenLabs API key on `/api/v1/proxy/elevenlabs/*` when `ELEVENLABS_API_KEY` is not set on the backend. |
| `X-Debug-Log` | Request | Send `1` (or `true`) to force inbound request/response and outbound provider telemetry logging for that call. |
| `X-Request-Id` | Request / Response | Correlation ID echoed on every HTTP response and propagated into background `GenerationJob` provider logs. |

### Normalized Error Code Catalog (`ErrorResponseDTO`)
All domain and upstream provider errors return a consistent `{"error": { ... }}` JSON envelope:

| `error.code` | Typical HTTP Status | `retryable` | Meaning |
| --- | --- | --- | --- |
| `VALIDATION_ERROR` | `400` / `422` | `false` | Unknown provider, invalid asset kind, or parameter out of range. |
| `INSUFFICIENT_CREDITS` | `402` | `false` | User credit balance (or upstream provider quota) is below required cost. |
| `NOT_FOUND` | `404` | `false` | Job, asset, or ElevenLabs `voice_id` does not exist or belongs to another user. |
| `CONFLICT` | `409` | `false` | Conflicting resource state. |
| `POLICY_REJECTED` | `422` | `false` | Prompt or composition plan hit copyright/safety rules (includes optional `suggestion`). |
| `RATE_LIMITED` | `429` | `true` | Upstream AI provider rate or concurrency limit reached. |
| `PROVIDER_ERROR` | `502` | `true` | Unexpected upstream error from ElevenLabs, Google Gemini/Veo, or OpenAI. |
| `PROVIDER_NOT_CONFIGURED` | `503` | `false` | Missing provider API key in backend environment (`ELEVENLABS_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`). |
| `PROVIDER_TIMEOUT` | `504` | `true` | Upstream HTTP request or Veo long-running operation exceeded timeout. |
""".strip()


def attach_custom_openapi(app: FastAPI, *, title: str, version: str = "1.0.0") -> None:
    """Attach a cached OpenAPI 3.1 schema generator enriched with security schemes and response headers."""

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema

        schema = get_openapi(
            title=title,
            version=version,
            summary="Multi-modal AI Voiceover, Music, Image, and Video Generation API",
            description=OPENAPI_DESCRIPTION,
            routes=app.routes,
            tags=OPENAPI_TAGS,
            contact={
                "name": "Atelier Content Creator Studio",
                "url": "https://github.com/uvas19/content-creator",
            },
            license_info={
                "name": "MIT",
                "identifier": "MIT",
            },
        )

        schema["servers"] = [
            {"url": "http://localhost:8000", "description": "Local FastAPI development server"},
            {"url": "/", "description": "Current origin / Vite dev proxy"},
        ]

        components = schema.setdefault("components", {})
        security_schemes = components.setdefault("securitySchemes", {})
        security_schemes["UserIdHeader"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-User-Id",
            "description": "User identifier scoping credits, jobs, and assets (defaults to 'dev-user' in local dev).",
        }

        # Document X-Request-Id correlation header on every operation's primary success response
        for path_item in schema.get("paths", {}).values():
            if not isinstance(path_item, dict):
                continue
            for method, operation in path_item.items():
                if method not in {"get", "post", "put", "delete", "patch"} or not isinstance(
                    operation, dict
                ):
                    continue
                for status_code, resp_obj in operation.get("responses", {}).items():
                    if str(status_code).startswith("2") and isinstance(resp_obj, dict):
                        headers = resp_obj.setdefault("headers", {})
                        headers.setdefault(
                            "X-Request-Id",
                            {
                                "description": "Unique request correlation ID echoed by telemetry middleware.",
                                "schema": {"type": "string", "example": "req_8f14e45fce"},
                            },
                        )

        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = custom_openapi  # type: ignore[method-assign]
