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
      elevenlabs_proxy/         # 1:1 streaming pass-through proxy for ElevenLabs Music & TTS APIs
      images/                   # Nano Banana (Gemini) & ChatGPT (OpenAI gpt-image-1)
      video/                    # Google Gemini Omni 1.2 Flash (/v1beta/interactions + Vertex Veo fallback)
      production/               # Unified end-to-end pipeline (TTS + Music + Keyframes + Clips + ffmpeg Stitch)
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

The full OpenAPI 3.1 Swagger specification—enriched with named sample requests, sample responses, request/response headers (`X-User-Id`, `Idempotency-Key`, `xi-api-key`, `X-Debug-Log`, `X-Request-Id`), and normalized `ErrorResponseDTO` error codes (`400`, `402`, `404`, `422`, `429`, `502`, `503`, `504`) across every module—is served both under `/api/v1` (so it works through `/api` frontend/gateway proxies) and at the root:

- **OpenAPI JSON Spec**: `GET /api/v1/openapi.json` (and `GET /openapi.json`)
- **Interactive Swagger UI**: `GET /api/v1/docs` (and `GET /docs`)
- **ReDoc Reference**: `GET /api/v1/redoc` (and `GET /redoc`)

## ElevenLabs 1:1 Pass-Through Proxy API (Music & TTS)

In addition to the async project job endpoints, the backend exposes direct 1:1 streaming proxy endpoints under `/api/v1/proxy/elevenlabs` that accept **the exact upstream ElevenLabs request JSON payloads and query parameters**, inject `ELEVENLABS_API_KEY` server-side (or accept a fallback `xi-api-key` header), redact credentials in outbound telemetry logs, and stream the raw ElevenLabs response & headers (`song-id`, `request-id`, `history-item-id`, `character-cost`):

- **Music Compose**: `POST /api/v1/proxy/elevenlabs/v1/music?output_format=mp3_48000_192`
- **Music Stream**: `POST /api/v1/proxy/elevenlabs/v1/music/stream?output_format=mp3_48000_192`
- **Music Detailed (`multipart/mixed`)**: `POST /api/v1/proxy/elevenlabs/v1/music/detailed`
- **Music Composition Plan**: `POST /api/v1/proxy/elevenlabs/v1/music/plan`
- **TTS Convert**: `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128`
- **TTS Stream**: `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/stream`
- **TTS With Timestamps**: `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/with-timestamps`
- **TTS Stream With Timestamps**: `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/stream/with-timestamps`

Because the sub-paths mirror `https://api.elevenlabs.io/v1/...` 1:1, you can also point the official ElevenLabs Python or JS/TS SDK directly at the proxy via `base_url="http://localhost:8000/api/v1/proxy/elevenlabs"`.

## Telemetry & Request/Response Logging

Configured via `.env` (and toggleable at runtime from the webapp top bar or REST API):

- `LOG_API_REQUESTS=false` — default state for inbound Frontend ↔ Backend request/response logging. Even when `false`, any individual request carrying header `X-Debug-Log: 1` is logged along with any background job it triggers.
- `LOG_OUTBOUND_PROVIDERS=true` — logs every outbound HTTP call to **ElevenLabs** (`elevenlabs_speech`, `elevenlabs_music`, `elevenlabs_proxy`), **Google** (`google_nano_banana`, `google_veo`), and **OpenAI** (`openai`) via `LoggingAsyncTransport`.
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
| `GET /api/v1/projects/{project_id}/jobs` | Project job history (`?modality=production\|speech\|music\|image\|video`) |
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
| `POST /api/v1/proxy/elevenlabs/v1/music` | 1:1 ElevenLabs Music Compose proxy (`prompt` / `composition_plan` / `music_length_ms`) |
| `POST /api/v1/proxy/elevenlabs/v1/music/stream` | 1:1 ElevenLabs Music Stream proxy |
| `POST /api/v1/proxy/elevenlabs/v1/music/detailed` | 1:1 ElevenLabs Music Detailed (`multipart/mixed`) proxy |
| `POST /api/v1/proxy/elevenlabs/v1/music/plan` | 1:1 ElevenLabs Music Composition Plan proxy |
| `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}` | 1:1 ElevenLabs TTS Convert proxy (`eleven_v4`, `voice_settings`, `language_code`, etc.) |
| `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/stream` | 1:1 ElevenLabs TTS Stream proxy |
| `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/with-timestamps` | 1:1 ElevenLabs TTS With Timestamps proxy |
| `POST /api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/stream/with-timestamps` | 1:1 ElevenLabs TTS Stream With Timestamps proxy |
| `POST /api/v1/projects/{project_id}/images/jobs` | Enqueue async image generation (`nano_banana` or `openai`, supports `Idempotency-Key`) |
| `POST /api/v1/projects/{project_id}/videos/jobs` | Enqueue async Gemini Omni 1.2 Flash video generation (accepts optional `reference_image_asset_id`) |
| `POST /api/v1/projects/{project_id}/productions/jobs` | Enqueue unified end-to-end video production (TTS + Music + Keyframes + Clips + `ffmpeg` Master Stitch) |
| `GET /api/v1/debug/logging` | Inspect runtime inbound/outbound logging toggle state |
| `PUT /api/v1/debug/logging` | Toggle `log_api_requests` / `log_outbound_providers` at runtime |
| `GET /api/v1/debug/logs` | Fetch recent sanitized inbound API & outbound provider log entries |
| `DELETE /api/v1/debug/logs` | Clear the in-memory telemetry log buffer |

## Running Tests

```bash
cd backend
.venv/bin/python -m pytest -v
```
