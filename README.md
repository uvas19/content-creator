# Content Creator Studio

Full-stack multi-modal AI content creation studio combining:

- **`backend/`** — Modular FastAPI service with a shared `core/` platform layer (async job queues, unified media asset registry, credit ledger, model catalog, normalized errors, and toggleable inbound/outbound API telemetry logging) and pluggable generation modules:
  - **Voiceover / Speech** (`modules/speech/`): ElevenLabs Eleven v4 (`eleven_v4` & `eleven_v4_turbo`, 90+ languages, inline expressive audio tags, EN/HI voice profiles, PVC clone strength)
  - **Music** (`modules/music/`): ElevenLabs Music `music_v2_5` (composition plans, presets, async compose)
  - **ElevenLabs 1:1 Pass-Through Proxy** (`modules/elevenlabs_proxy/`): Direct streaming proxy for ElevenLabs Music (`/api/v1/proxy/elevenlabs/v1/music*`) and Text-to-Speech (`/api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}*`) matching upstream ElevenLabs request payloads & query parameters 1:1 (and usable directly as an ElevenLabs SDK `base_url`)
  - **Images** (`modules/images/`): Nano Banana (Google Gemini) & ChatGPT Image (`gpt-image-1`)
  - **Video** (`modules/video/`): Google **Gemini Omni 1.2 Flash** (`gemini-omni-1.2-flash` via `/v1beta/interactions` + image-to-video asset chaining, with Vertex AI `veo-*` `:predictLongRunning` fallback)
  - **Unified Video Production** (`modules/production/`): Single-call end-to-end pipeline (`POST /api/v1/projects/{project_id}/productions/jobs`) orchestrating TTS voiceover, Music score, chained/independent Keyframe Images, Gemini Omni 1.2 Flash Video Clips (`@image:*` & last-frame chaining), and `ffmpeg` Master Stitching & Audio Mixing
- **`frontend/`** — React + TypeScript + Vite creative studio webapp (`Atelier`) exposing **Production Studio** (single-page unified builder + JSON mode), Voiceover Studio, Music Studio, Image Studio, Video Studio, Asset Library, an Active Jobs drawer, and a live **API Logs toggle + Call Inspector drawer** wired directly to `backend/`.

## Quick Start (macOS / Linux)

1. **Backend** (port `8000`, Python 3.11+):
   ```bash
   cd backend
   python3 -m venv .venv
   source .venv/bin/activate
   .venv/bin/python -m pip install -r requirements.txt
   cp .env.example .env   # add your API keys
   .venv/bin/python -m uvicorn app.main:app --reload --port 8000
   ```
2. **Frontend** (port `5173`, proxies `/api` to port `8000`):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## OpenAPI 3.1 / Swagger Specification

- **Raw OpenAPI 3.1 JSON Spec** (includes sample requests, sample responses, headers, and normalized error codes across all modules):
  - `GET http://localhost:8000/api/v1/openapi.json` (also reachable via the Vite frontend proxy at `http://localhost:5173/api/v1/openapi.json` and root `http://localhost:8000/openapi.json`)
- **Interactive Swagger UI**: `http://localhost:8000/api/v1/docs` (or `http://localhost:8000/docs`, also proxied at `http://localhost:5173/api/v1/docs`)
- **ReDoc Reference**: `http://localhost:8000/api/v1/redoc` (or `http://localhost:8000/redoc`)

## Standalone CLI Scripts (`scripts/`)

All scripts under `scripts/` use **Python 3's standard library only** (zero `pip` dependencies), read a JSON input file (or CLI arguments), auto-discover `ELEVENLABS_API_KEY` / `GEMINI_API_KEY` from your environment or `.env` (`./.env` or `backend/.env`), and save generated media into **dedicated per-script `output/` subfolders** (`output/productions/<production_name>/`, `output/music/`, `output/tts/`, `output/images/`, `output/image_series/<series_name>/`, `output/video/`, `output/video_series/<series_name>/`, `output/stitched/`, overridable via `--output-dir` or `-o`):

```bash
# 0. Unified End-to-End Video Production (TTS + Music + Chained Keyframes + Gemini Omni Clips + ffmpeg Stitch)
#    -> scripts/output/productions/studio_day_to_night_reel/studio_day_to_night_reel_final.mp4 + production_manifest.json
export ELEVENLABS_API_KEY="your_elevenlabs_api_key"
export GEMINI_API_KEY="your_gemini_api_key"
python3 scripts/produce_video.py scripts/sample_production.json
python3 scripts/produce_video.py scripts/sample_production.json --dry-run
python3 scripts/produce_video.py scripts/sample_production.json --resume   # re-runs only changed stages

# 1. ElevenLabs Music Composition Plan -> scripts/output/music/sample_composition_plan.mp3
python3 scripts/compose_music_from_plan.py scripts/sample_composition_plan.json

# 2. ElevenLabs Text-to-Speech (Eleven v4) -> scripts/output/tts/sample_tts_request.mp3
python3 scripts/synthesize_tts.py scripts/sample_tts_request.json

# 3. Google Gemini (Nano Banana) / Imagen ("Veo Images") -> scripts/output/images/sample_veo_image.png
python3 scripts/generate_veo_image.py scripts/sample_veo_image.json

# 4. Chained N-Image Progressive Series (Image 1 has no reference; Image k uses saved Image k-1 as reference)
#    -> scripts/output/image_series/studio_day_to_night/step_01.png .. step_04.png + manifest.json
python3 scripts/generate_image_series.py scripts/sample_image_series.json

# 5. Google Gemini Omni 1.2 Flash Single Video Clip (optional --start-image and/or --end-image + --duration)
#    -> scripts/output/video/sample_veo_video.mp4
python3 scripts/generate_veo_video.py scripts/sample_veo_video.json

# 6. Multi-Clip Gemini Omni 1.2 Flash Video Series in a Single Command (prompts + start/end frames + durations)
#    -> scripts/output/video_series/studio_day_to_night_video_series/clip_01..03.mp4 + concat_list.txt + manifest.json
python3 scripts/generate_video_series.py scripts/sample_video_series.json

#    Or auto-pair consecutive (start, end) frames from a generate_image_series.py folder in one command:
python3 scripts/generate_video_series.py \
  --series-name desk_timelapse \
  --frames-dir scripts/output/image_series/studio_day_to_night \
  --prompts "Morning to desk setup" "Afternoon to golden hour" "Golden hour to starry night" \
  --durations 8 8 8

#    Or pass explicit per-clip prompts, start frames, end frames ('none' to omit), and durations:
python3 scripts/generate_video_series.py \
  --series-name custom_reel \
  --prompts "Clip 1 interpolation" "Clip 2 start-only" "Clip 3 text-only" \
  --start-images step_01.png step_02.png none \
  --end-images   step_02.png none        none \
  --durations    8           6           4

#    Or sequentially extract each rendered clip's final video frame via ffmpeg as the next clip's start frame
#    (optionally mixing --start-image / --end-image or per-clip --start-images / --end-images as needed):
python3 scripts/generate_video_series.py scripts/sample_chained_video_series.json
python3 scripts/generate_video_series.py \
  --series-name continuous_shot \
  --chain-last-frame \
  --start-image opening_frame.png \
  --end-image finale_frame.png \
  --end-images 2=midpoint_keyframe.png \
  --prompts "Drone enters sunlit atrium" "Glides past indoor waterfall" "Ascends to rooftop sunset" \
  --durations 8 8 8 \
  --stitch

# 7. Programmatically Stitch Video Clips Together (requires ffmpeg on PATH)
#    a) Fast lossless stream-copy stitch of a video_series folder -> scripts/output/stitched/<series_name>.mp4
python3 scripts/stitch_videos.py scripts/output/video_series/studio_day_to_night_video_series

#    b) Stitch with 0.5s crossfade transitions, per-clip speed-up/slow-mo (--speeds), + ElevenLabs music & voiceover:
python3 scripts/stitch_videos.py scripts/output/video_series/studio_day_to_night_video_series \
  --speeds 1.25 0.5 1.5 \
  --smooth-slowmo \
  --crossfade 0.5 \
  --transition fade \
  --music scripts/output/music/sample_composition_plan.mp3 \
  --music-volume 0.2 \
  --voiceover scripts/output/tts/sample_tts_request.mp3

#    c) Or stitch from a JSON project specification -> scripts/output/stitched/studio_day_to_night_final.mp4
python3 scripts/stitch_videos.py scripts/sample_stitch_project.json
```

## Request/Response & Outbound Provider Logging

- **Live Webapp Toggle**: Click **`API Logs: OFF / ON`** in the top bar of the webapp to toggle Frontend ↔ Backend request/response logging (printed in both Browser DevTools Console and the FastAPI terminal, correlated via `X-Request-Id`).
- **Outbound Provider Calls**: Every outbound call from the backend to **ElevenLabs** (Music & Eleven v4 TTS), **Google** (Nano Banana & Veo), and **OpenAI** (`gpt-image-1`) is logged automatically with API keys redacted, large base64 blobs truncated, and `req_id` / `job_id` correlation.
- **In-App Call Inspector**: Click **`Inspector`** in the top bar to browse, filter (`Frontend → API` vs `Outbound Providers`), expand sanitized request/response payloads, or open **`Swagger UI`** / **`OpenAPI JSON`** directly.

See [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md) for detailed API docs, `.env` flags, and testing commands.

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
