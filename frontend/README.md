# Atelier — Content Creator Webapp (`frontend/`)

React + TypeScript + Vite frontend connected directly to the multi-module FastAPI backend (`backend/`).

## Screens & Shell Controls

- **Production Studio** — combined single-page end-to-end builder (Voiceover + Background Music + Chained/Independent Keyframe Images + Gemini Omni 1.2 Flash Video Clips + `ffmpeg` Master Stitching & Audio Mix) with per-clip playback speed (`0.25x`–`4x`) & optical-flow slow-mo, `@image:*` frame wiring, bidirectional **Visual Builder ↔ Unified JSON** mode, JSON export for `scripts/produce_video.py`, and live 5-stage progress tracking.
- **Voiceover Studio** — ElevenLabs **Eleven v4** (`eleven_v4` & `eleven_v4_turbo`) with dedicated English (`EN`) & Hindi (`HI`) voice profiles, custom Voice ID pinning, inline expressive `[audio tags]`, v4-native voice controls (`Stability`, `Similarity`, `Clone Strength`), and one-click **"Score Music"** duration handoff.
- **Music Studio** — starter presets from `GET /api/v1/music/presets`, free 0-credit composition plan drafting (`POST /api/v1/projects/{id}/music/plans`), interactive multi-section timeline editor, quick instrumental prompt mode, and async audio generation.
- **Image Studio** — dynamic provider toggle (`Nano Banana` vs `ChatGPT Image`), aspect ratio & quality controls, gallery preview, and one-click **"Animate in Veo"** handoff.
- **Video Studio** — Google **Gemini Omni 1.2 Flash** controls (`4s`, `8s`, `15s`) with a **Reference Image Picker** pulling directly from project images for image-to-video generation.
- **Asset Library** — unified filterable media library (`All | Voiceovers | Music | Images | Video`).
- **Top-Bar Telemetry & Jobs Controls**:
  - **`API Logs: OFF / ON`** — persists in `localStorage` (`atelier.debugApiLogs.v1`), logs collapsible `[API] METHOD /path -> STATUS (ms) [req_id]` groups in Browser DevTools Console, attaches `X-Debug-Log: 1` on requests, and syncs `PUT /api/v1/debug/logging` on the FastAPI backend.
  - **`Inspector` Drawer** — live viewer for both `Frontend → API` calls and `Outbound Providers` calls (`elevenlabs_speech`, `elevenlabs_music`, `google_nano_banana`, `google_veo`, `openai`) with expandable sanitized JSON payloads, `Clear` button, and direct **`Swagger UI`** (`/api/v1/docs`) & **`OpenAPI JSON`** (`/api/v1/openapi.json`) shortcuts.
  - **`Jobs` Drawer** — tracks active and completed async generation jobs across all studios.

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

### Full-audio extension & background-music timing

- **Video never cuts the audio off.** By default (`extend_to_audio: true` / `--extend-to-audio`), when the voiceover
  (plus `voiceover_delay_seconds`) or explicitly timed music is longer than the stitched clips, the last frame is held
  so the final video lasts for the whole audio. Use `--no-extend-to-audio` (or `"extend_to_audio": false`) to trim audio
  to the video length instead. Extending forces re-encode mode.
- **Music start & duration.** `--music-start SECONDS` / `--music-duration SECONDS` (stitch config keys
  `music_start_seconds`, `music_duration_seconds`) start the music at an offset and play it for a fixed window
  (looped or trimmed, faded out at the window's end). In `produce_video.py` / Production Studio set `music.start_seconds`
  and `music.duration_seconds`; when no `duration_ms` is given, the generated track is sized to the window.

### Audio is never clipped: choose how the video grows to fit it

If the voiceover / timed music is longer than the video clips, the full audio is kept and the video is lengthened
using `extend_mode` (`--extend-mode` on `stitch_videos.py` and `produce_video.py`; `stitch.extend_mode` in JSON):

| Mode | Behavior | Cost |
| :-- | :-- | :-- |
| `hold` (default) | Freeze the last frame until the audio ends | free |
| `loop` | Repeat the stitched clip sequence | free |
| `slow` | Slow every clip down uniformly so video length == audio length | free |
| `generate` (`produce_video.py` only) | Generate extra continuation clips that start from the last frame of the final clip (`stitch.extension_prompt`, `extension_clip_seconds` (default 8), `max_extension_clips` (default 6)); leftover gap is held | Gemini clip credits |

Adding clips afterwards: re-run `produce_video.py <json> --resume --extend-mode generate`. Existing clips, voiceover and
music are reused from cache; only the missing continuation clips (saved in `clips_extension/`) are generated.
The web app's Production Studio offers `hold` / `loop` / `slow`.
