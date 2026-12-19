# Content Creator Studio

Full-stack multi-modal AI content creation studio combining:

- **`backend/`** — Modular FastAPI service with a shared `core/` platform layer (async job queues, unified media asset registry, credit ledger, model catalog, normalized errors) and pluggable generation modules:
  - **Music** (`modules/music/`): ElevenLabs Music `music_v2_5` (composition plans, presets, async compose)
  - **Images** (`modules/images/`): Nano Banana (Google Gemini) & ChatGPT Image (`gpt-image-1`)
  - **Video** (`modules/video/`): Google Veo (`predictLongRunning` + image-to-video asset chaining)
- **`frontend/`** — React + TypeScript + Vite creative studio webapp (`Atelier`) exposing Music Studio, Image Studio, Video Studio, Asset Library, and an Active Jobs drawer wired directly to `backend/`.

## Quick Start

1. **Backend** (port `8000`):
   ```bash
   cd backend
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env   # add your API keys
   uvicorn app.main:app --reload --port 8000
   ```
2. **Frontend** (port `5173`, proxies `/api` to port `8000`):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

See [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md) for detailed API docs and testing commands.
