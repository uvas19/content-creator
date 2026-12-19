"""Starter composition plan presets exposed to the webapp Music Studio screen."""

from __future__ import annotations

import json
from pathlib import Path

from app.modules.music.schemas import CompositionPlanDTO, MusicPresetDTO

PRESETS_DIR = Path(__file__).resolve().parent / "presets"

_PRESET_METADATA: dict[str, tuple[str, str]] = {
    "cinematic_video_plan": (
        "Cinematic Video Score",
        "50s instrumental arc (Intro -> Build -> Climax -> Outro) for trailers and product launches.",
    ),
    "youtube_background_plan": (
        "YouTube / Vlog Background Bed",
        "45s upbeat voiceover-friendly lo-fi/acoustic bed with clean intro hook and outro sting.",
    ),
}


def load_music_presets() -> list[MusicPresetDTO]:
    """Load and validate bundled JSON composition plan presets."""
    presets: list[MusicPresetDTO] = []
    if not PRESETS_DIR.exists():
        return presets

    for path in sorted(PRESETS_DIR.glob("*.json")):
        preset_id = path.stem
        raw = json.loads(path.read_text(encoding="utf-8"))
        plan = CompositionPlanDTO.model_validate(raw)
        name, description = _PRESET_METADATA.get(
            preset_id,
            (preset_id.replace("_", " ").title(), "Starter composition plan preset."),
        )
        presets.append(
            MusicPresetDTO(
                id=preset_id,
                name=name,
                description=description,
                total_duration_ms=plan.total_duration_ms,
                plan=plan,
            )
        )
    return presets
