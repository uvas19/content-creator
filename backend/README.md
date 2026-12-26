# Content Creator Backend API

Modular FastAPI backend for multi-modal AI media creation, built to power multiple webapp screens (Voiceover Studio, Music Studio, Image Studio, Video Studio, and a shared Project Asset Library).

## Architecture

```text
backend/
  app/
    main.py                     # FastAPI app factory, CORS, telemetry middleware, DI wiring
    config.py                   # Centralized Pydantic Settings
    core/
      auth.py                   # User identity hook (swap for JWT / Firebase Auth)
      assets.py                 # Unified MediaAsset registry (enables cross-module chaining)
      billing.py                # Credit reserve -> commit / auto-refund ledger
      catalog.py                # Model catalog exposed via GET /api/v1/models
      errors.py                 # Normalized GenerationError + ErrorResponseDTO OpenAPI specs
      jobs.py                   # Async JobManager (per-modality concurrency + idempotency)
      openapi_spec.py           # OpenAPI 3.1 / Swagger metadata, security schemes & error catalog
      router.py                 # Shared platform, OpenAPI JSON, & telemetry endpoints
      storage.py                # StorageBackend protocol + LocalStorageBackend (swap for GCS/S3)
      telemetry.py              # Inbound API + outbound provider httpx logging & secret redaction
    modules/
      speech/                   # ElevenLabs Eleven v4 & v4 Turbo TTS (EN/HI profiles, audio tags, async synthesis)
      music/                    # ElevenLabs Music v2.5 (plans, presets, async compose)
      images/                   # Nano Banana (Gemini) & ChatGPT (OpenAI gpt-image-1)
      video/                    # Google Veo (async operation polling + image-to-video)
```

## Quick Start (Python 3.11+)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env            # Add API keys for the providers you want enabled
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

## OpenAPI 3.1 / Swagger Specification

The full OpenAPI 3.1 Swagger specification—enriched with named sample requests, sample responses, request/response headers (`X-User-Id`, `Idempotency-Key`, `X-Debug-Log`, `X-Request-Id`), and normalized `ErrorResponseDTO` error codes (`400`, `402`, `404`, `422`, `429`, `502`, `503`, `504`) across every module—is served both under `/api/v1` (so it works through `/api` frontend/gateway proxies) and at the root:

- **OpenAPI JSON Spec**: `GET /api/v1/openapi.json` (and `GET /openapi.json`)
- **Interactive Swagger UI**: `GET /api/v1/docs` (and `GET /docs`)
- **ReDoc Reference**: `GET /api/v1/redoc` (and `GET /redoc`)

## Telemetry & Request/Response Logging

Configured via `.env` (and toggleable at runtime from the webapp top bar or REST API):

- `LOG_API_REQUESTS=false` — default state for inbound Frontend ↔ Backend request/response logging. Even when `false`, any individual request carrying header `X-Debug-Log: 1` is logged along with any background job it triggers.
- `LOG_OUTBOUND_PROVIDERS=true` — logs every outbound HTTP call to **ElevenLabs** (`elevenlabs_speech`, `elevenlabs_music`), **Google** (`google_nano_banana`, `google_veo`), and **OpenAI** (`openai`) via `LoggingAsyncTransport`.
- **Safety guardrails**: `xi-api-key`, `x-goog-api-key`, and `Authorization` headers (plus `?key=` query params) are automatically masked, base64 media fields (`b64_json`, `inlineData.data`, `bytesBase64Encoded`) are truncated, and streaming audio/video responses log byte counts on stream completion without buffering full media files in RAM.

## API Overview

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service health check |
| `GET /api/v1/openapi.json` | Full OpenAPI 3.1 / Swagger JSON specification (examples, schemas, error codes) |
| `GET /api/v1/docs` | Interactive Swagger UI (also served at `/docs`; ReDoc at `/api/v1/redoc` & `/redoc`) |
| `GET /api/v1/models` | List available models & capabilities across `speech`, `music`, `image`, `video` |
| `GET /api/v1/credits` | Current user's credit balance |
| `GET /api/v1/jobs/{job_id}` | Unified job status polling across all modalities |
| `GET /api/v1/projects/{project_id}/jobs` | Project job history (`?modality=speech\|music\|image\|video`) |
| `GET /api/v1/projects/{project_id}/assets` | Shared project media library (`?kind=audio\|image\|video`) |
| `GET /api/v1/assets/{asset_id}` | Single generated media asset metadata & download URL |
| `GET /api/v1/assets/{asset_id}/content` | Download generated asset bytes (local dev; swap for signed GCS/S3 URLs in prod) |
| `GET /api/v1/speech/profiles` | Configured & recommended default Voice IDs per language (`en`, `hi`) |
| `GET /api/v1/speech/voices` | List ElevenLabs voices (pinned EN/HI first, then custom/cloned, then premade) |
| `GET /api/v1/speech/voices/{voice_id}` | Resolve metadata & sample `preview_url` for any custom ElevenLabs `voice_id` |
| `POST /api/v1/projects/{project_id}/speech/jobs` | Enqueue async ElevenLabs v4 TTS synthesis (auto-routes EN/HI voice if `voice_id` omitted) |
| `GET /api/v1/music/presets` | Starter video background music composition plans |
| `POST /api/v1/projects/{project_id}/music/plans` | Draft an editable composition plan from a prompt (0 credits) |
| `POST /api/v1/projects/{project_id}/music/jobs` | Enqueue async ElevenLabs Music composition (`202 Accepted`, supports `Idempotency-Key`) |
| `POST /api/v1/projects/{project_id}/images/jobs` | Enqueue async image generation (`nano_banana` or `openai`, supports `Idempotency-Key`) |
| `POST /api/v1/projects/{project_id}/videos/jobs` | Enqueue async Veo video generation (accepts optional `reference_image_asset_id`) |
| `GET /api/v1/debug/logging` | Inspect runtime inbound/outbound logging toggle state |
| `PUT /api/v1/debug/logging` | Toggle `log_api_requests` / `log_outbound_providers` at runtime |
| `GET /api/v1/debug/logs` | Fetch recent sanitized inbound API & outbound provider log entries |
| `DELETE /api/v1/debug/logs` | Clear the in-memory telemetry log buffer |

## Running Tests

```bash
cd backend
.venv/bin/python -m pytest -v
```
