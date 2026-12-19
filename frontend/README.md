# Atelier — Content Creator Webapp (`frontend/`)

React + TypeScript + Vite frontend connected directly to the multi-module FastAPI backend (`backend/`).

## Screens

- **Voiceover Studio** — ElevenLabs voice catalog (`GET /api/v1/speech/voices`) with inline sample previews, model toggle (`Multilingual v2` vs `Flash v2.5`), voice tuning sliders (`Stability`, `Similarity Boost`, `Style`, `Speed`, `Speaker Boost`), async narration synthesis, and one-click **"Score Music"** duration handoff.
- **Music Studio** — starter presets from `GET /api/v1/music/presets`, free 0-credit composition plan drafting (`POST /api/v1/projects/{id}/music/plans`), interactive multi-section timeline editor, quick instrumental prompt mode, and async audio generation.
- **Image Studio** — dynamic provider toggle (`Nano Banana` vs `ChatGPT Image`), aspect ratio & quality controls, gallery preview, and one-click **"Animate in Veo"** handoff.
- **Video Studio** — Google Veo controls with a **Reference Image Picker** pulling directly from project images for image-to-video generation.
- **Asset Library** — unified filterable media library (`All | Voiceovers | Music | Images | Video`) plus a persistent **Active Jobs Drawer** and live credit counter in the studio shell.

## Local Development

Start the FastAPI backend in one terminal:

```bash
cd backend
source .venv/bin/activate
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

Then start the Vite dev server in a second terminal (proxies `/api` and `/health` to `http://localhost:8000` automatically):

```bash
cd frontend
npm install
npm run dev
```

## Build & Lint

```bash
cd frontend
npm run lint
npm run build
```
