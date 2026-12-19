# Content Creator Backend API

Modular FastAPI backend for multi-modal AI media creation, built to power multiple webapp screens (Voiceover Studio, Music Studio, Image Studio, Video Studio, and a shared Project Asset Library).

## Architecture

```text
backend/
  app/
    main.py                     # FastAPI app factory, CORS, error handler, DI wiring
    config.py                   # Centralized Pydantic Settings
    core/
      auth.py                   # User identity hook (swap for JWT / Firebase Auth)
      assets.py                 # Unified MediaAsset registry (enables cross-module chaining)
      billing.py                # Credit reserve -> commit / auto-refund ledger
      catalog.py                # Model catalog exposed via GET /api/v1/models
      errors.py                 # Normalized GenerationError contract across all providers
      jobs.py                   # Async JobManager (per-modality concurrency + idempotency)
      router.py                 # Shared platform endpoints (/models, /credits, /jobs, /assets)
      storage.py                # StorageBackend protocol + LocalStorageBackend (swap for GCS/S3)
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

Interactive OpenAPI docs (and schema for frontend TypeScript codegen) are served at `http://localhost:8000/docs` and `http://localhost:8000/openapi.json`.

## API Overview

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service health check |
| `GET /api/v1/models` | List available models & capabilities across `speech`, `music`, `image`, `video` |
| `GET /api/v1/credits` | Current user's credit balance |
| `GET /api/v1/jobs/{job_id}` | Unified job status polling across all modalities |
| `GET /api/v1/projects/{project_id}/jobs` | Project job history (`?modality=speech\|music\|image\|video`) |
| `GET /api/v1/projects/{project_id}/assets` | Shared project media library (`?kind=audio\|image\|video`) |
| `GET /api/v1/assets/{asset_id}/content` | Download generated asset bytes (local dev; swap for signed GCS/S3 URLs in prod) |
| `GET /api/v1/speech/profiles` | Configured & recommended default Voice IDs per language (`en`, `hi`) |
| `GET /api/v1/speech/voices` | List ElevenLabs voices (pinned EN/HI first, then custom/cloned, then premade) |
| `GET /api/v1/speech/voices/{voice_id}` | Resolve metadata & sample `preview_url` for any custom ElevenLabs `voice_id` |
| `POST /api/v1/projects/{project_id}/speech/jobs` | Enqueue async ElevenLabs TTS synthesis (auto-routes EN/HI voice if `voice_id` omitted) |
| `GET /api/v1/music/presets` | Starter video background music composition plans |
| `POST /api/v1/projects/{project_id}/music/plans` | Draft an editable composition plan from a prompt (0 credits) |
| `POST /api/v1/projects/{project_id}/music/jobs` | Enqueue async ElevenLabs Music composition (`202 Accepted`, supports `Idempotency-Key`) |
| `POST /api/v1/projects/{project_id}/images/jobs` | Enqueue async image generation (`nano_banana` or `openai`, supports `Idempotency-Key`) |
| `POST /api/v1/projects/{project_id}/videos/jobs` | Enqueue async Veo video generation (accepts optional `reference_image_asset_id`) |

## Running Tests

```bash
cd backend
.venv/bin/python -m pytest -v
```
