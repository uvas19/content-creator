# ElevenLabs Video Background Music Integration

A lightweight Python client and CLI for composing structured background music for videos using the **ElevenLabs Music API** (`music_v2_5`).

Supports:
- **Composition plans** (multi-section tracks with Intro, Build, Climax, Outro timing and per-section style controls)
- **Free plan drafting** via `/v1/music/plan` (0 credits) so you can inspect and tweak JSON sections before generating audio
- **Quick prompt-to-music** (instrumental by default for video voiceover beds)
- **Local plan validation** and graceful handling of `bad_prompt` / `bad_composition_plan` suggestions

> **Note:** The ElevenLabs Music API requires a paid ElevenLabs subscription. This integration defaults to `music_v2_5` (`music_v1` is deprecated).

## Setup

```bash
cd elevenlabs-music
source .venv/bin/activate
cp .env.example .env
# Edit .env and set your ELEVENLABS_API_KEY
```

Or install into your own environment:

```bash
pip install -r requirements.txt
```

## CLI Usage

### 1. Draft a composition plan from a prompt (0 credits)

```bash
python compose_music.py plan \
  --prompt "Modern cinematic background music for a 45-second product launch video, instrumental only, warm synths building to an uplifting peak and clean outro" \
  --duration-sec 45 \
  --output output/launch_plan.json
```

Inspect or edit `output/launch_plan.json` (adjust section `duration_ms`, `positive_styles`, or `negative_styles`), then validate it locally:

```bash
python compose_music.py validate output/launch_plan.json
```

### 2. Compose music from a composition plan

Use your generated plan or one of the ready-to-use templates in `examples/`:

```bash
python compose_music.py compose \
  --plan examples/cinematic_video_plan.json \
  --output output/cinematic_bg.mp3
```

```bash
python compose_music.py compose \
  --plan examples/youtube_background_plan.json \
  --format mp3_48000_192 \
  --output output/youtube_bg.mp3
```

### 3. Quick single-prompt compose (instrumental by default)

```bash
python compose_music.py compose \
  --prompt "Warm lo-fi beats with soft Rhodes piano and subtle vinyl crackle for a coding tutorial" \
  --duration-sec 30 \
  --output output/tutorial_bg.mp3
```

Add `--allow-vocals` if you want vocals allowed.

## Python Library Usage

```python
from elevenlabs_music import (
    SectionSpec,
    VideoMusicComposer,
    build_composition_plan,
    save_composition_plan,
)

composer = VideoMusicComposer()  # Reads ELEVENLABS_API_KEY from env or .env

# Option A: Build a structured multi-section plan in Python
plan = build_composition_plan(
    [
        SectionSpec(
            name="Intro",
            duration_ms=8_000,
            positive_styles=[
                "warm ambient indie instrumental",
                "soft fingerpicked acoustic guitar",
                "gentle synth pad",
                "100 BPM",
                "C major",
                "clean modern mix",
            ],
        ),
        SectionSpec(
            name="Main Bed",
            duration_ms=24_000,
            positive_styles=[
                "light steady drum groove",
                "warm bassline",
                "subtle rhythmic pulse with room for voiceover",
            ],
        ),
        SectionSpec(
            name="Outro",
            duration_ms=8_000,
            positive_styles=["gentle acoustic guitar resolution", "smooth fade out"],
        ),
    ],
    instrumental=True,  # Automatically excludes vocals/lyrics/singing on every section
)

save_composition_plan(plan, "output/my_video_plan.json")
composer.compose_from_plan(plan, "output/my_video_bg.mp3")

# Option B: Generate a plan with ElevenLabs (0 credits), tweak it, then compose
draft_plan = composer.create_plan(
    "Energetic upbeat corporate demo background music, instrumental",
    duration_ms=30_000,
)
composer.compose_from_plan(draft_plan, "output/demo_bg.mp3")
```

## Running Tests

```bash
pytest -v
```
