#!/usr/bin/env python3
"""Standalone end-to-end AI video production orchestrator (`TTS + Music + Images + Video Clips + Stitch`).

Reads a single unified JSON production specification (see `scripts/sample_production.json`) and
orchestrates all 5 creative stages in one command using Python 3's standard library + `ffmpeg`:

  1. **Voiceover / Text-to-Speech (`tts`)** — ElevenLabs Eleven v4 (`POST /v1/text-to-speech/{voice_id}`),
     single script, multi-segment narration, or an existing audio file.
  2. **Background Music (`music`)** — ElevenLabs Music v2.5 (`POST /v1/music`) from either a free-form
     `prompt` (auto-sized to the video timeline duration) or a multi-section `composition_plan.chunks`.
  3. **Keyframe Images (`images`)** — Google Gemini (`gemini-2.5-flash-image`) / Imagen in either
     `chained_series` mode (Image k uses saved Image k-1 as reference) or `independent` mode, exposing
     symbolic `@image:<id>` and `@image:<1..N>` handles to the video stage.
  4. **Video Clips (`videos`)** — Google Gemini Omni 1.2 Flash (`POST /v1beta/interactions`) or Vertex Veo,
     resolving `@image:*` start/end frames, automatic consecutive keyframe pairing, or sequential
     `--chain-last-frame` extraction across clips.
  5. **Master Stitch & Multi-Track Mix (`stitch`)** — `ffmpeg` stitching (lossless stream copy or
     `xfade` crossfade transitions) mixing original clip audio, ElevenLabs voiceover, and ducked/faded
     background music into `<production_name>_final.mp4` + `production_manifest.json`.

Independent upstream tracks (`tts`, `music`, and `images`) execute in parallel by default, and
`--resume` checkpoints each stage by input hash so tweaking transitions or music volume re-runs only
the changed stage without regenerating images or video clips.

Usage:
    export ELEVENLABS_API_KEY="your_elevenlabs_api_key"
    export GEMINI_API_KEY="your_gemini_api_key"

    # Full end-to-end production run:
    python3 scripts/produce_video.py scripts/sample_production.json

    # Inspect the resolved 5-stage DAG & @image:* frame wiring without calling APIs:
    python3 scripts/produce_video.py scripts/sample_production.json --dry-run

    # Re-run after tweaking crossfade / music volume, reusing cached images & video clips:
    python3 scripts/produce_video.py scripts/sample_production.json --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

VALID_STAGES = ("tts", "music", "images", "videos", "stitch")
DEFAULT_ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_NONE_TOKENS = {"", "none", "null", "nil", "-"}


class StagePlanSummary(NamedTuple):
    """Human-readable and machine-serializable summary of a planned production stage."""

    stage: str
    enabled: bool
    fingerprint: str
    details: dict[str, Any]


class ProductionPlan(NamedTuple):
    """Validated, normalized multi-stage execution plan for `produce_video.py`."""

    production_name: str
    aspect_ratio: str
    base_dir: Path
    production_dir: Path
    final_output_path: Path
    manifest_path: Path
    expected_timeline_seconds: float
    tts_config: dict[str, Any] | None
    music_config: dict[str, Any] | None
    images_config: dict[str, Any] | None
    videos_config: dict[str, Any]
    stitch_config: dict[str, Any] | None
    stage_summaries: list[StagePlanSummary]


def _load_sibling_module(module_filename: str) -> Any:
    script_dir = Path(__file__).resolve().parent
    module_path = script_dir / module_filename
    module_key = f"_cc_standalone_{module_path.stem}"
    if module_key in sys.modules:
        return sys.modules[module_key]
    spec = importlib.util.spec_from_file_location(module_key, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling script: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_key] = mod
    spec.loader.exec_module(mod)
    return mod


def _slugify_name(raw: str, fallback: str = "production") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or fallback


def _fingerprint_payload(data: Any) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _is_stage_enabled(section: Any) -> bool:
    if section is None or section is False:
        return False
    if isinstance(section, dict):
        return bool(section.get("enabled", True))
    if isinstance(section, (str, list)):
        return bool(section)
    return False


def _compile_scenes_shorthand(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Expand optional top-level `scenes: [...]` shorthand into `tts`, `images`, and `videos` blocks."""
    scenes = raw_data.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        return raw_data

    expanded = copy.deepcopy(raw_data)
    narrations: list[str] = []
    image_steps: list[dict[str, Any]] = []
    video_clips: list[dict[str, Any]] = []

    for idx, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene #{idx} in 'scenes' must be a JSON object.")
        scene_id = _slugify_name(str(scene.get("id") or scene.get("name") or f"scene_{idx:02d}"))
        narration = str(scene.get("narration") or scene.get("voiceover") or "").strip()
        if narration:
            narrations.append(narration)

        img_prompt = str(scene.get("image_prompt") or "").strip()
        has_scene_image = False
        if img_prompt:
            image_steps.append(
                {
                    "id": scene_id,
                    "prompt": img_prompt,
                    **(
                        {"aspect_ratio": scene["aspect_ratio"]}
                        if scene.get("aspect_ratio")
                        else {}
                    ),
                }
            )
            has_scene_image = True

        vid_prompt = str(scene.get("video_prompt") or scene.get("prompt") or img_prompt).strip()
        if not vid_prompt:
            raise ValueError(
                f"Scene #{idx} must specify 'video_prompt' (or 'prompt' / 'image_prompt')."
            )
        dur = int(scene.get("duration_seconds") or scene.get("duration") or 8)
        clip_entry: dict[str, Any] = {
            "name": scene_id,
            "prompt": vid_prompt,
            "duration_seconds": dur,
        }
        if scene.get("speed") is not None or scene.get("playback_rate") is not None:
            clip_entry["speed"] = (
                scene["speed"] if scene.get("speed") is not None else scene["playback_rate"]
            )
        if scene.get("start_image") is not None:
            clip_entry["start_image"] = scene["start_image"]
        elif has_scene_image:
            clip_entry["start_image"] = f"@image:{scene_id}"
        if scene.get("end_image") is not None:
            clip_entry["end_image"] = scene["end_image"]
        video_clips.append(clip_entry)

    if "tts" not in expanded and "speech" not in expanded and "voiceover" not in expanded and narrations:
        expanded["tts"] = {"text": " ".join(narrations)}
    if "images" not in expanded and image_steps:
        expanded["images"] = {"mode": "chained_series", "steps": image_steps}
    if "videos" not in expanded:
        expanded["videos"] = {"clips": video_clips}

    return expanded


def _strip_stitch_only_clip_fields(videos_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `videos_cfg` without stitch-time speed fields so `--resume` reuses raw clips when only speed changes."""
    cleaned = {k: copy.deepcopy(v) for k, v in videos_cfg.items() if k not in {"speed", "speeds", "clip_speeds"}}
    if isinstance(cleaned.get("clips"), list):
        cleaned["clips"] = [
            {ck: cv for ck, cv in c.items() if ck not in {"speed", "playback_rate"}}
            if isinstance(c, dict)
            else c
            for c in cleaned["clips"]
        ]
    return cleaned


def _estimate_videos_duration_seconds(
    videos_cfg: dict[str, Any],
    *,
    crossfade_seconds: float,
    stitch_cfg: dict[str, Any] | None = None,
    cli_default_speed: float | None = None,
    cli_speeds: list[str] | None = None,
) -> tuple[int, float, list[float]]:
    """Return `(clip_count, expected_stitched_duration_seconds, resolved_clip_speeds)` before executing generation."""
    default_dur = int(videos_cfg.get("duration_seconds") or videos_cfg.get("duration") or 8)
    clip_durations: list[float] = []
    per_clip_raw_speeds: list[Any] = []

    if isinstance(videos_cfg.get("clips"), list) and videos_cfg["clips"]:
        for clip in videos_cfg["clips"]:
            raw_d = (
                (clip.get("duration_seconds") or clip.get("duration") or default_dur)
                if isinstance(clip, dict)
                else default_dur
            )
            if isinstance(raw_d, str) and raw_d.strip().lower().endswith("s"):
                dur_val = float(raw_d.strip()[:-1])
            else:
                dur_val = float(raw_d)
            clip_durations.append(dur_val)
            if isinstance(clip, dict):
                per_clip_raw_speeds.append(
                    clip.get("speed") if clip.get("speed") is not None else clip.get("playback_rate")
                )
            else:
                per_clip_raw_speeds.append(None)
    elif isinstance(videos_cfg.get("prompts"), list) and videos_cfg["prompts"]:
        prompts = videos_cfg["prompts"]
        raw_durs = videos_cfg.get("durations")
        if isinstance(raw_durs, list) and len(raw_durs) == len(prompts):
            clip_durations = [float(d) for d in raw_durs]
        elif isinstance(raw_durs, list) and len(raw_durs) == 1:
            clip_durations = [float(raw_durs[0])] * len(prompts)
        elif isinstance(raw_durs, (int, float)):
            clip_durations = [float(raw_durs)] * len(prompts)
        else:
            clip_durations = [float(default_dur)] * len(prompts)
        per_clip_raw_speeds = [None] * len(prompts)
    else:
        raise ValueError(
            "Production 'videos' section must contain a non-empty 'clips' or 'prompts' list."
        )

    count = len(clip_durations)
    stitch_mod = _load_sibling_module("stitch_videos.py")
    stitch_dict = stitch_cfg if isinstance(stitch_cfg, dict) else {}
    cfg_default_speed = (
        stitch_dict.get("speed")
        if stitch_dict.get("speed") is not None
        else (
            stitch_dict.get("default_speed")
            if stitch_dict.get("default_speed") is not None
            else videos_cfg.get("speed")
        )
    )
    cfg_speeds = (
        stitch_dict.get("clip_speeds")
        if stitch_dict.get("clip_speeds") is not None
        else (
            stitch_dict.get("speeds")
            if stitch_dict.get("speeds") is not None
            else (
                videos_cfg.get("clip_speeds")
                if videos_cfg.get("clip_speeds") is not None
                else videos_cfg.get("speeds")
            )
        )
    )
    resolved_speeds: list[float] = stitch_mod.resolve_per_clip_speeds(
        count=count,
        per_item_raw_speeds=per_clip_raw_speeds,
        config_default_speed=cfg_default_speed,
        config_speeds=cfg_speeds,
        cli_default_speed=cli_default_speed,
        cli_speeds=cli_speeds,
    )

    effective_durations = [d / s for d, s in zip(clip_durations, resolved_speeds)]
    eff_cf = crossfade_seconds if count >= 2 and crossfade_seconds > 0 else 0.0
    if eff_cf > 0:
        shortest_post_speed = min(effective_durations)
        if eff_cf >= shortest_post_speed:
            raise ValueError(
                f"stitch.crossfade_seconds ({eff_cf:.2f}s) must be smaller than the shortest "
                f"post-speed clip duration ({shortest_post_speed:.2f}s)."
            )
    total = sum(effective_durations) - max(0, count - 1) * eff_cf
    return count, round(max(0.25, total), 3), resolved_speeds


def _extract_declared_image_keys(images_cfg: dict[str, Any] | None) -> list[tuple[int, str | None, str]]:
    """Return `[(1_based_index, optional_id_label, prompt_preview), ...]` declared in `images`."""
    if not images_cfg or not _is_stage_enabled(images_cfg):
        return []
    raw_items = images_cfg.get("steps") if "steps" in images_cfg else images_cfg.get("prompts")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Enabled 'images' section must include a non-empty 'steps' or 'prompts' array.")

    entries: list[tuple[int, str | None, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, str):
            prompt = item.strip()
            step_id = None
        elif isinstance(item, dict):
            prompt = str(item.get("prompt") or item.get("existing_path") or "").strip()
            raw_id = item.get("id") or item.get("name") or item.get("label")
            step_id = _slugify_name(str(raw_id), fallback=f"step_{idx}") if raw_id else None
        else:
            raise ValueError(f"Image step #{idx} must be a string or JSON object.")
        if not prompt:
            raise ValueError(f"Image step #{idx} must include a non-empty 'prompt' (or 'existing_path').")
        if step_id:
            if step_id in seen_ids:
                raise ValueError(f"Duplicate image step id '{step_id}' in 'images.steps'.")
            seen_ids.add(step_id)
        entries.append((idx, step_id, prompt))
    return entries


def _validate_symbolic_image_ref(
    token: str,
    *,
    valid_keys: set[str],
    has_images_stage: bool,
    context_label: str,
) -> None:
    if not token.startswith("@image:"):
        return
    ref_key = token[len("@image:") :].strip()
    if not has_images_stage:
        raise ValueError(
            f"{context_label} references '{token}', but the 'images' stage is disabled or missing."
        )
    slug_key = _slugify_name(ref_key, fallback="")
    if ref_key not in valid_keys and slug_key not in valid_keys:
        raise ValueError(
            f"{context_label} references unknown generated image '{token}'. "
            f"Available @image keys: {sorted(valid_keys)}."
        )


def build_production_plan(
    raw_data: Any,
    *,
    base_dir: Path,
    default_name: str,
    production_name_override: str | None = None,
    output_dir_override: Path | None = None,
    final_output_override: Path | None = None,
    aspect_ratio_override: str | None = None,
    speed_override: float | None = None,
    speeds_override: list[str] | None = None,
    smooth_slowmo_override: bool | None = None,
    only_stages: set[str] | None = None,
    skip_stages: set[str] | None = None,
) -> ProductionPlan:
    """Validate and normalize a raw unified production JSON dictionary into a `ProductionPlan`."""
    if not isinstance(raw_data, dict):
        raise ValueError("Production specification must be a JSON object.")

    expanded = _compile_scenes_shorthand(raw_data)
    prod_name = _slugify_name(
        str(
            production_name_override
            or expanded.get("production_name")
            or expanded.get("name")
            or default_name
        )
    )
    aspect_ratio = str(aspect_ratio_override or expanded.get("aspect_ratio") or "16:9").strip()

    production_dir = (
        output_dir_override.expanduser().resolve()
        if output_dir_override is not None
        else (base_dir.resolve() / "output" / "productions" / prod_name)
    )
    final_output_path = (
        final_output_override.expanduser().resolve()
        if final_output_override is not None
        else (production_dir / f"{prod_name}_final.mp4")
    )
    manifest_path = production_dir / "production_manifest.json"

    def _stage_active(stage_name: str, raw_section: Any, default_when_absent: bool = False) -> bool:
        if only_stages is not None and stage_name not in only_stages:
            return False
        if skip_stages is not None and stage_name in skip_stages:
            return False
        if raw_section is None:
            return default_when_absent
        return _is_stage_enabled(raw_section)

    raw_tts = expanded.get("tts") or expanded.get("speech") or expanded.get("voiceover")
    if isinstance(raw_tts, str):
        raw_tts = {"text": raw_tts}

    raw_music = expanded.get("music")
    if isinstance(raw_music, str):
        raw_music = {"prompt": raw_music}

    raw_images = expanded.get("images")
    if isinstance(raw_images, list):
        raw_images = {"steps": raw_images}

    raw_videos = expanded.get("videos")
    if isinstance(raw_videos, list):
        raw_videos = {"clips": raw_videos}
    if not isinstance(raw_videos, dict):
        raise ValueError("Production JSON must include a 'videos' object (or 'scenes' array).")

    raw_stitch = expanded.get("stitch")
    if raw_stitch is None:
        raw_stitch = {"enabled": True}
    elif isinstance(raw_stitch, bool):
        raw_stitch = {"enabled": raw_stitch}

    stitch_enabled = _stage_active("stitch", raw_stitch, default_when_absent=True)
    stitch_cf = float(raw_stitch.get("crossfade_seconds", raw_stitch.get("crossfade", 0.0)) or 0.0) if isinstance(raw_stitch, dict) else 0.0
    clip_count, expected_timeline_sec, resolved_clip_speeds = _estimate_videos_duration_seconds(
        raw_videos,
        crossfade_seconds=stitch_cf if stitch_enabled else 0.0,
        stitch_cfg=raw_stitch if isinstance(raw_stitch, dict) else None,
        cli_default_speed=speed_override,
        cli_speeds=speeds_override,
    )

    # Normalize TTS config
    tts_cfg: dict[str, Any] | None = None
    if _stage_active("tts", raw_tts):
        assert isinstance(raw_tts, dict)
        tts_cfg = copy.deepcopy(raw_tts)
        has_existing = bool(tts_cfg.get("audio_path") or tts_cfg.get("existing_path"))
        has_text = bool(str(tts_cfg.get("text", "")).strip())
        has_segments = isinstance(tts_cfg.get("segments"), list) and len(tts_cfg["segments"]) > 0
        if not (has_existing or has_text or has_segments):
            raise ValueError(
                "Enabled 'tts' section must provide 'text', 'segments', or 'audio_path'."
            )

    # Normalize Music config (auto-sizing prompt music_length_ms to timeline when omitted)
    music_cfg: dict[str, Any] | None = None
    if _stage_active("music", raw_music):
        assert isinstance(raw_music, dict)
        music_cfg = copy.deepcopy(raw_music)
        has_existing = bool(music_cfg.get("audio_path") or music_cfg.get("existing_path"))
        has_plan = isinstance(music_cfg.get("composition_plan"), dict) or isinstance(
            music_cfg.get("chunks"), list
        )
        has_prompt = bool(str(music_cfg.get("prompt", "")).strip())
        if not (has_existing or has_plan or has_prompt):
            raise ValueError(
                "Enabled 'music' section must provide 'prompt', 'composition_plan'/'chunks', or 'audio_path'."
            )
        if has_prompt and not has_plan and not has_existing:
            raw_ms = music_cfg.get("duration_ms") or music_cfg.get("music_length_ms")
            if raw_ms is None:
                window_s = music_cfg.get("duration_seconds")
                basis_s = float(window_s) if window_s else expected_timeline_sec
                auto_ms = max(3_000, min(600_000, int(round(basis_s * 1000.0))))
                music_cfg["duration_ms"] = auto_ms
            else:
                music_cfg["duration_ms"] = max(3_000, min(600_000, int(raw_ms)))

    # Normalize Images config & collect valid @image:* keys
    images_cfg: dict[str, Any] | None = None
    declared_images: list[tuple[int, str | None, str]] = []
    valid_image_keys: set[str] = set()
    if _stage_active("images", raw_images):
        assert isinstance(raw_images, dict)
        images_cfg = copy.deepcopy(raw_images)
        images_cfg.setdefault("aspect_ratio", aspect_ratio)
        images_cfg.setdefault(
            "mode",
            "chained_series"
            if len(images_cfg.get("steps") or images_cfg.get("prompts") or []) > 1
            else "independent",
        )
        if images_cfg["mode"] not in {"chained_series", "independent"}:
            raise ValueError("images.mode must be either 'chained_series' or 'independent'.")
        declared_images = _extract_declared_image_keys(images_cfg)
        for idx, step_id, _ in declared_images:
            valid_image_keys.add(str(idx))
            if step_id:
                valid_image_keys.add(step_id)

    # Normalize Videos config & validate @image:* symbolic references up-front
    videos_enabled = _stage_active("videos", raw_videos, default_when_absent=True)
    videos_cfg = copy.deepcopy(raw_videos)
    videos_cfg["enabled"] = videos_enabled
    videos_cfg.setdefault("aspect_ratio", aspect_ratio)
    videos_cfg.setdefault("model_id", "gemini-omni-1.2-flash")

    if videos_enabled:
        for top_field in ("initial_image", "start_image", "final_image", "end_image"):
            if isinstance(videos_cfg.get(top_field), str):
                _validate_symbolic_image_ref(
                    videos_cfg[top_field].strip(),
                    valid_keys=valid_image_keys,
                    has_images_stage=images_cfg is not None,
                    context_label=f"videos.{top_field}",
                )
        if isinstance(videos_cfg.get("clips"), list):
            for c_idx, clip in enumerate(videos_cfg["clips"], start=1):
                if not isinstance(clip, dict):
                    continue
                for f_key in (
                    "start_image",
                    "start_image_path",
                    "first_frame_path",
                    "reference_image_path",
                    "end_image",
                    "end_image_path",
                    "last_frame_path",
                ):
                    val = clip.get(f_key)
                    if isinstance(val, str):
                        _validate_symbolic_image_ref(
                            val.strip(),
                            valid_keys=valid_image_keys,
                            has_images_stage=images_cfg is not None,
                            context_label=f"videos.clips[{c_idx}].{f_key}",
                        )

    stitch_cfg: dict[str, Any] | None = None
    if stitch_enabled:
        assert isinstance(raw_stitch, dict)
        stitch_cfg = copy.deepcopy(raw_stitch)
        stitch_cfg["clip_speeds"] = resolved_clip_speeds
        if music_cfg is not None:
            # Music playback window: `music.start_seconds` / `music.duration_seconds` feed the stitch mix
            if music_cfg.get("start_seconds") is not None:
                stitch_cfg.setdefault("music_start_seconds", music_cfg["start_seconds"])
            if music_cfg.get("duration_seconds") is not None:
                stitch_cfg.setdefault("music_duration_seconds", music_cfg["duration_seconds"])
        if smooth_slowmo_override is not None:
            stitch_cfg["smooth_slowmo"] = smooth_slowmo_override

    summaries = [
        StagePlanSummary(
            stage="tts",
            enabled=tts_cfg is not None,
            fingerprint=_fingerprint_payload(tts_cfg) if tts_cfg else "",
            details=(
                {
                    "mode": (
                        "existing_file"
                        if (tts_cfg.get("audio_path") or tts_cfg.get("existing_path"))
                        else ("multi_segment" if tts_cfg.get("segments") else "single_script")
                    ),
                    "model_id": tts_cfg.get("model_id", "eleven_v4"),
                }
                if tts_cfg
                else {}
            ),
        ),
        StagePlanSummary(
            stage="music",
            enabled=music_cfg is not None,
            fingerprint=(
                _fingerprint_payload(
                    {k: v for k, v in music_cfg.items() if k not in {"start_seconds", "duration_seconds"}}
                    | {"duration_ms": music_cfg.get("duration_ms")}
                )
                if music_cfg
                else ""
            ),
            details=(
                {
                    "mode": (
                        "existing_file"
                        if (music_cfg.get("audio_path") or music_cfg.get("existing_path"))
                        else (
                            "composition_plan"
                            if (music_cfg.get("composition_plan") or music_cfg.get("chunks"))
                            else "prompt"
                        )
                    ),
                    "model_id": music_cfg.get("model_id", "music_v2_5"),
                    "duration_ms": music_cfg.get("duration_ms"),
                }
                if music_cfg
                else {}
            ),
        ),
        StagePlanSummary(
            stage="images",
            enabled=images_cfg is not None,
            fingerprint=_fingerprint_payload(images_cfg) if images_cfg else "",
            details=(
                {
                    "mode": images_cfg.get("mode"),
                    "model_id": images_cfg.get("model_id", "gemini-2.5-flash-image"),
                    "count": len(declared_images),
                    "handles": [
                        f"@image:{step_id or idx}" for idx, step_id, _ in declared_images
                    ],
                }
                if images_cfg
                else {}
            ),
        ),
        StagePlanSummary(
            stage="videos",
            enabled=videos_enabled,
            fingerprint=(
                _fingerprint_payload(_strip_stitch_only_clip_fields(videos_cfg))
                if videos_enabled
                else ""
            ),
            details=(
                {
                    "model_id": videos_cfg.get("model_id"),
                    "clip_count": clip_count,
                    "chain_last_frame": bool(videos_cfg.get("chain_last_frame", False)),
                    "aspect_ratio": videos_cfg.get("aspect_ratio"),
                }
                if videos_enabled
                else {}
            ),
        ),
        StagePlanSummary(
            stage="stitch",
            enabled=stitch_cfg is not None,
            fingerprint=_fingerprint_payload(stitch_cfg) if stitch_cfg else "",
            details=(
                {
                    "mode": stitch_cfg.get("mode", "auto"),
                    "crossfade_seconds": stitch_cf if clip_count >= 2 else 0.0,
                    "clip_speeds": resolved_clip_speeds,
                    "smooth_slowmo": bool(stitch_cfg.get("smooth_slowmo", False)),
                    "expected_timeline_seconds": expected_timeline_sec,
                    "final_output": str(final_output_path),
                }
                if stitch_cfg
                else {}
            ),
        ),
    ]

    return ProductionPlan(
        production_name=prod_name,
        aspect_ratio=aspect_ratio,
        base_dir=base_dir.resolve(),
        production_dir=production_dir,
        final_output_path=final_output_path,
        manifest_path=manifest_path,
        expected_timeline_seconds=expected_timeline_sec,
        tts_config=tts_cfg,
        music_config=music_cfg,
        images_config=images_cfg,
        videos_config=videos_cfg,
        stitch_config=stitch_cfg,
        stage_summaries=summaries,
    )


def _resolve_existing_file(raw_path: str, base_dir: Path, label: str) -> Path:
    cand = Path(raw_path).expanduser()
    if cand.is_absolute():
        if cand.is_file():
            return cand.resolve()
        raise FileNotFoundError(f"{label} not found: {cand}")
    for option in ((base_dir / cand).resolve(), (Path.cwd() / cand).resolve()):
        if option.is_file():
            return option
    raise FileNotFoundError(f"{label} '{raw_path}' not found relative to {base_dir}")


def _run_tts_stage(
    tts_cfg: dict[str, Any],
    *,
    base_dir: Path,
    audio_dir: Path,
    elevenlabs_api_key: str | None,
    elevenlabs_base_url: str,
    dotenv_map: dict[str, str],
    ca_bundle: Path | None,
    timeout_seconds: float,
) -> Path:
    existing_raw = tts_cfg.get("audio_path") or tts_cfg.get("existing_path")
    if existing_raw:
        resolved = _resolve_existing_file(str(existing_raw), base_dir, "TTS audio_path")
        print(f"[TTS] Using existing voiceover audio: {resolved}")
        return resolved

    tts_mod = _load_sibling_module("synthesize_tts.py")
    audio_dir.mkdir(parents=True, exist_ok=True)

    segments = tts_cfg.get("segments")
    if isinstance(segments, list) and segments:
        seg_paths: list[Path] = []
        for idx, seg in enumerate(segments, start=1):
            seg_obj = {"text": seg} if isinstance(seg, str) else dict(seg)
            for inherited_key in ("model_id", "language_code", "voice_id", "output_format", "voice_settings"):
                if inherited_key in tts_cfg and inherited_key not in seg_obj:
                    seg_obj[inherited_key] = tts_cfg[inherited_key]
            tmp_json = audio_dir / f".tts_segment_{idx:02d}.json"
            tmp_json.write_text(json.dumps(seg_obj), encoding="utf-8")
            try:
                seg_out = tts_mod.synthesize_and_download(
                    tmp_json,
                    api_key=elevenlabs_api_key,
                    base_url=elevenlabs_base_url,
                    output_path=audio_dir / f"voiceover_seg_{idx:02d}.mp3",
                    dotenv_map=dotenv_map,
                    ca_bundle=ca_bundle,
                    timeout_seconds=timeout_seconds,
                )
                seg_paths.append(seg_out)
            finally:
                tmp_json.unlink(missing_ok=True)

        if len(seg_paths) == 1:
            final_vo = audio_dir / f"voiceover{seg_paths[0].suffix}"
            shutil.copyfile(seg_paths[0], final_vo)
            return final_vo

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg is required on PATH to concatenate multi-segment TTS audio.")
        concat_txt = audio_dir / ".tts_concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.name}'" for p in seg_paths) + "\n",
            encoding="utf-8",
        )
        merged_vo = audio_dir / "voiceover.mp3"
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-c:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    str(merged_vo),
                ],
                check=True,
            )
        finally:
            concat_txt.unlink(missing_ok=True)
        return merged_vo

    output_fmt = str(tts_cfg.get("output_format") or tts_mod.DEFAULT_OUTPUT_FORMAT)
    ext = tts_mod.infer_extension(output_fmt)
    target_vo = audio_dir / f"voiceover{ext}"
    tmp_json = audio_dir / ".tts_request.json"
    tmp_json.write_text(json.dumps(tts_cfg), encoding="utf-8")
    try:
        return tts_mod.synthesize_and_download(
            tmp_json,
            api_key=elevenlabs_api_key,
            base_url=elevenlabs_base_url,
            output_path=target_vo,
            dotenv_map=dotenv_map,
            ca_bundle=ca_bundle,
            timeout_seconds=timeout_seconds,
        )
    finally:
        tmp_json.unlink(missing_ok=True)


def _run_music_stage(
    music_cfg: dict[str, Any],
    *,
    base_dir: Path,
    audio_dir: Path,
    elevenlabs_api_key: str | None,
    elevenlabs_base_url: str,
    ca_bundle: Path | None,
    timeout_seconds: float,
) -> Path:
    existing_raw = music_cfg.get("audio_path") or music_cfg.get("existing_path")
    if existing_raw:
        resolved = _resolve_existing_file(str(existing_raw), base_dir, "Music audio_path")
        print(f"[Music] Using existing music track: {resolved}")
        return resolved

    music_mod = _load_sibling_module("compose_music_from_plan.py")
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_fmt = str(music_cfg.get("output_format") or music_mod.DEFAULT_OUTPUT_FORMAT)
    ext = music_mod.infer_extension(output_fmt)
    target_music = audio_dir / f"music{ext}"

    # 1. Composition plan mode (`composition_plan.chunks` or `chunks`)
    if isinstance(music_cfg.get("composition_plan"), dict) or isinstance(
        music_cfg.get("chunks"), list
    ):
        tmp_plan = audio_dir / ".music_plan.json"
        tmp_plan.write_text(json.dumps(music_cfg), encoding="utf-8")
        try:
            return music_mod.compose_and_download(
                tmp_plan,
                api_key=elevenlabs_api_key,
                base_url=elevenlabs_base_url,
                output_format=output_fmt,
                output_path=target_music,
                ca_bundle=ca_bundle,
                timeout_seconds=timeout_seconds,
            )
        finally:
            tmp_plan.unlink(missing_ok=True)

    # 2. Direct prompt mode (`POST /v1/music?output_format=...` with `prompt` + `music_length_ms`)
    prompt = str(music_cfg.get("prompt", "")).strip()
    duration_ms = int(music_cfg.get("duration_ms") or music_cfg.get("music_length_ms") or 15_000)
    model_id = str(music_cfg.get("model_id") or music_mod.DEFAULT_MODEL_ID)
    payload: dict[str, Any] = {
        "prompt": prompt,
        "music_length_ms": duration_ms,
        "force_instrumental": bool(music_cfg.get("force_instrumental", True)),
        "model_id": model_id,
    }
    if music_cfg.get("seed") is not None:
        payload["seed"] = int(music_cfg["seed"])

    query = urllib.parse.urlencode({"output_format": output_fmt})
    endpoint = f"{elevenlabs_base_url.rstrip('/')}/v1/music?{query}"
    headers = {
        "Content-Type": "application/json",
        "Accept": "audio/*, application/octet-stream",
    }
    if elevenlabs_api_key:
        headers["xi-api-key"] = elevenlabs_api_key

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    ssl_ctx = music_mod.build_ssl_context(ca_bundle)
    print(
        f"[Music] Composing {duration_ms / 1000:.1f}s background score "
        f"(model={model_id}, instrumental={payload['force_instrumental']}) ..."
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            content_type = resp.headers.get("Content-Type", "")
            real_ext = music_mod.infer_extension(output_fmt, content_type)
            final_music_path = target_music.with_suffix(real_ext)
            with final_music_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(65_536)
                    if not chunk:
                        break
                    out_f.write(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(music_mod.format_http_error(exc)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {endpoint}: {exc.reason}") from exc

    print(f"[Music] Saved background score to: {final_music_path}")
    return final_music_path


def _run_images_stage(
    images_cfg: dict[str, Any],
    *,
    base_dir: Path,
    images_dir: Path,
    gemini_api_key: str,
    gemini_base_url: str,
    ca_bundle: Path | None,
    timeout_seconds: float,
) -> tuple[list[Path], dict[str, Path]]:
    """Execute `images` stage and return `(ordered_paths, symbolic_handle_map)`."""
    images_dir.mkdir(parents=True, exist_ok=True)
    declared = _extract_declared_image_keys(images_cfg)
    mode = str(images_cfg.get("mode") or "chained_series")
    aspect_ratio = str(images_cfg.get("aspect_ratio") or "16:9")
    model_id = str(images_cfg.get("model_id") or "gemini-2.5-flash-image")

    ordered_paths: list[Path] = []
    if mode == "chained_series":
        series_mod = _load_sibling_module("generate_image_series.py")
        raw_items = images_cfg.get("steps") if "steps" in images_cfg else images_cfg.get("prompts")
        normalized_steps: list[dict[str, Any]] = []
        for (idx, step_id, _), orig in zip(declared, raw_items):
            if isinstance(orig, dict):
                step_entry = dict(orig)
                if step_id and not (step_entry.get("name") or step_entry.get("label")):
                    step_entry["name"] = step_id
                normalized_steps.append(step_entry)
            else:
                normalized_steps.append({"prompt": str(orig), "name": f"frame_{idx:02d}"})

        series_payload: dict[str, Any] = {
            "series_name": images_dir.name,
            "model_id": model_id,
            "aspect_ratio": aspect_ratio,
            "steps": normalized_steps,
        }
        if images_cfg.get("initial_reference_image_path"):
            series_payload["initial_reference_image_path"] = images_cfg[
                "initial_reference_image_path"
            ]

        ordered_paths = series_mod.generate_chained_series(
            series_payload,
            base_dir=base_dir,
            default_series_name="keyframes",
            api_key=gemini_api_key,
            base_url=gemini_base_url,
            output_dir=images_dir,
            ca_bundle=ca_bundle,
            timeout_seconds=timeout_seconds,
        )
    else:
        img_mod = _load_sibling_module("generate_veo_image.py")
        raw_items = images_cfg.get("steps") if "steps" in images_cfg else images_cfg.get("prompts")
        pad_w = max(2, len(str(len(declared))))
        for (idx, step_id, _), orig in zip(declared, raw_items):
            if isinstance(orig, dict) and orig.get("existing_path"):
                existing_img = _resolve_existing_file(
                    str(orig["existing_path"]), base_dir, f"Image step #{idx}"
                )
                ordered_paths.append(existing_img)
                continue

            item_dict = dict(orig) if isinstance(orig, dict) else {"prompt": str(orig)}
            item_dict.setdefault("model_id", model_id)
            item_dict.setdefault("aspect_ratio", aspect_ratio)
            slug_part = f"_{step_id}" if step_id else ""
            target_stub = images_dir / f"step_{str(idx).zfill(pad_w)}{slug_part}.png"
            tmp_json = images_dir / f".img_req_{idx:02d}.json"
            tmp_json.write_text(json.dumps(item_dict), encoding="utf-8")
            try:
                saved = img_mod.generate_and_download_image(
                    tmp_json,
                    api_key=gemini_api_key,
                    base_url=gemini_base_url,
                    output_path=target_stub,
                    ca_bundle=ca_bundle,
                    timeout_seconds=timeout_seconds,
                )
                ordered_paths.append(saved)
            finally:
                tmp_json.unlink(missing_ok=True)

    registry: dict[str, Path] = {}
    for (idx, step_id, _), path in zip(declared, ordered_paths):
        registry[str(idx)] = path
        if step_id:
            registry[step_id] = path
    return ordered_paths, registry


def _resolve_video_frame_token(
    raw_val: Any,
    *,
    image_registry: dict[str, Path],
) -> Any:
    if not isinstance(raw_val, str):
        return raw_val
    cleaned = raw_val.strip()
    if not cleaned.startswith("@image:"):
        return raw_val
    ref_key = cleaned[len("@image:") :].strip()
    slug_key = _slugify_name(ref_key, fallback="")
    if ref_key in image_registry:
        return str(image_registry[ref_key])
    if slug_key in image_registry:
        return str(image_registry[slug_key])
    raise KeyError(
        f"Unresolved image reference '{cleaned}'. Available generated @image handles: "
        f"{sorted(image_registry)}."
    )


def _wire_generated_images_into_videos_config(
    videos_cfg: dict[str, Any],
    *,
    ordered_images: list[Path],
    image_registry: dict[str, Path],
) -> dict[str, Any]:
    """Replace `@image:<id_or_index>` tokens and optional `frame_pairing` rules with concrete paths."""
    wired = copy.deepcopy(videos_cfg)
    for top_field in (
        "initial_image",
        "initial_image_path",
        "first_image_path",
        "start_image",
        "start_image_path",
        "final_image",
        "final_image_path",
        "last_image_path",
        "end_image",
        "end_image_path",
    ):
        if top_field in wired:
            wired[top_field] = _resolve_video_frame_token(
                wired[top_field], image_registry=image_registry
            )

    pairing = str(wired.get("frame_pairing") or "").strip().lower()
    if isinstance(wired.get("clips"), list):
        clips = wired["clips"]
        for idx, clip in enumerate(clips):
            if not isinstance(clip, dict):
                continue
            for f_key in (
                "start_image",
                "start_image_path",
                "first_frame_path",
                "reference_image_path",
                "end_image",
                "end_image_path",
                "last_frame_path",
            ):
                if f_key in clip:
                    clip[f_key] = _resolve_video_frame_token(
                        clip[f_key], image_registry=image_registry
                    )

            has_explicit_start = any(
                clip.get(k) not in (None, "")
                for k in ("start_image", "start_image_path", "first_frame_path", "reference_image_path")
            )
            has_explicit_end = any(
                clip.get(k) not in (None, "")
                for k in ("end_image", "end_image_path", "last_frame_path")
            )
            if pairing == "consecutive_images" and ordered_images:
                if not has_explicit_start and idx < len(ordered_images):
                    clip["start_image_path"] = str(ordered_images[idx])
                if not has_explicit_end and (idx + 1) < len(ordered_images):
                    clip["end_image_path"] = str(ordered_images[idx + 1])
            elif pairing == "step_start" and ordered_images:
                if not has_explicit_start and idx < len(ordered_images):
                    clip["start_image_path"] = str(ordered_images[idx])

    elif isinstance(wired.get("prompts"), list) and ordered_images:
        if (
            pairing in {"consecutive_images", "auto"}
            or wired.get("use_generated_images") is True
        ) and not wired.get("frames") and not wired.get("frames_dir"):
            wired["frames"] = [str(p) for p in ordered_images]

    return wired


def _plan_extension_clips(
    *,
    clip_paths: list[Path],
    stitch_cfg: dict[str, Any],
    voiceover_path: Path | None,
    music_path: Path | None,
) -> tuple[float, list[int]]:
    """Return `(gap_seconds, extension_clip_durations)` needed so video clips cover the full audio."""
    stitch_mod = _load_sibling_module("stitch_videos.py")
    ffprobe_bin = shutil.which("ffprobe")
    speeds = stitch_mod.resolve_per_clip_speeds(
        count=len(clip_paths), config_speeds=stitch_cfg.get("clip_speeds")
    )
    eff = []
    for path, spd in zip(clip_paths, speeds):
        info = stitch_mod.probe_clip(path, ffprobe_bin=ffprobe_bin)
        eff.append(info.duration / spd)
    cf = float(stitch_cfg.get("crossfade_seconds", stitch_cfg.get("crossfade", 0.0)) or 0.0)
    video_dur = stitch_mod.compute_stitched_duration(eff, crossfade_seconds=cf if len(eff) > 1 else 0.0)

    audio_end = 0.0
    if voiceover_path is not None:
        vo_len = stitch_mod.probe_audio_duration(voiceover_path, ffprobe_bin=ffprobe_bin)
        if vo_len:
            audio_end = max(audio_end, float(stitch_cfg.get("voiceover_delay_seconds", 0.0) or 0.0) + vo_len)
    if music_path is not None:
        start = float(stitch_cfg.get("music_start_seconds", 0.0) or 0.0)
        if stitch_cfg.get("music_duration_seconds") is not None:
            audio_end = max(audio_end, start + float(stitch_cfg["music_duration_seconds"]))
        elif not stitch_cfg.get("loop_music", True):
            mu_len = stitch_mod.probe_audio_duration(music_path, ffprobe_bin=ffprobe_bin)
            if mu_len:
                audio_end = max(audio_end, start + mu_len)

    gap = audio_end - video_dur
    if gap <= 0.25:
        return 0.0, []

    ext_len = max(3, min(16, int(stitch_cfg.get("extension_clip_seconds") or 8)))
    max_clips = max(1, int(stitch_cfg.get("max_extension_clips") or 6))
    step = max(1.0, ext_len - cf)
    count = min(max_clips, int(math.ceil(gap / step)))
    durations = [ext_len] * count
    remaining = gap - (count - 1) * step
    durations[-1] = max(3, min(16, int(math.ceil(remaining + cf))))
    return gap, durations


def _run_extension_clips_stage(
    *,
    plan: "ProductionPlan",
    clip_paths: list[Path],
    stitch_cfg: dict[str, Any],
    voiceover_path: Path | None,
    music_path: Path | None,
    prior_stages: dict[str, Any],
    resume: bool,
    gemini_api_key: str | None,
    gemini_base_url: str,
    poll_interval_seconds: float,
    max_wait_seconds: float,
    timeout_seconds: float,
    ca_bundle: Path | None,
    stage_records: dict[str, Any],
) -> list[Path]:
    """Generate extra continuation clips so video lasts as long as the audio (`extend_mode: generate`)."""
    gap, durations = _plan_extension_clips(
        clip_paths=clip_paths,
        stitch_cfg=stitch_cfg,
        voiceover_path=voiceover_path,
        music_path=music_path,
    )
    if not durations:
        print("[Extension] Video clips already cover the full audio; no extra clips needed.")
        return []

    vseries_mod = _load_sibling_module("generate_video_series.py")
    videos_cfg = plan.videos_config
    base_clips = videos_cfg.get("clips") if isinstance(videos_cfg.get("clips"), list) else []
    last_prompt = ""
    if base_clips and isinstance(base_clips[-1], dict):
        last_prompt = str(base_clips[-1].get("prompt") or "")
    ext_prompt = str(
        stitch_cfg.get("extension_prompt")
        or videos_cfg.get("extension_prompt")
        or f"Continue the same scene seamlessly with gentle, natural motion. {last_prompt}".strip()
    )

    ext_dir = plan.production_dir / "clips_extension"
    fingerprint = _fingerprint_payload(
        {
            "gap": round(gap, 1),
            "durations": durations,
            "prompt": ext_prompt,
            "last_clip": str(clip_paths[-1]),
            "model": videos_cfg.get("model_id"),
        }
    )
    prev = prior_stages.get("extension")
    if (
        resume
        and isinstance(prev, dict)
        and prev.get("fingerprint") == fingerprint
        and isinstance(prev.get("outputs"), list)
        and prev["outputs"]
        and all(Path(p).is_file() for p in prev["outputs"])
    ):
        print(f"[Extension] Reusing {len(prev['outputs'])} cached extension clip(s) (--resume).")
        stage_records["extension"] = prev
        return [Path(p) for p in prev["outputs"]]

    ext_dir.mkdir(parents=True, exist_ok=True)
    last_frame_png = ext_dir / "_seed_last_frame.png"
    vseries_mod.extract_last_video_frame(clip_paths[-1], last_frame_png)
    print(
        f"[Extension] Audio is {gap:.1f}s longer than the video; generating "
        f"{len(durations)} continuation clip(s) {durations}s ..."
    )
    clips_spec: list[dict[str, Any]] = []
    for idx, dur in enumerate(durations, start=1):
        entry: dict[str, Any] = {
            "name": f"extension_{idx:02d}",
            "prompt": ext_prompt,
            "duration_seconds": dur,
        }
        if idx == 1:
            entry["start_image_path"] = str(last_frame_png)
        clips_spec.append(entry)
    ext_paths = vseries_mod.generate_multi_clip_series(
        {
            "model_id": videos_cfg.get("model_id"),
            "aspect_ratio": videos_cfg.get("aspect_ratio"),
            "resolution": videos_cfg.get("resolution"),
            "chain_last_frame": True,
            "clips": clips_spec,
        },
        base_dir=plan.base_dir,
        default_series_name=f"{plan.production_name}_extension",
        api_key=gemini_api_key or "",
        base_url=gemini_base_url,
        output_dir=ext_dir,
        concurrency=1,
        stitch=False,
        poll_interval_seconds=poll_interval_seconds,
        max_wait_seconds=max_wait_seconds,
        ca_bundle=ca_bundle,
        timeout_seconds=timeout_seconds,
    )
    stage_records["extension"] = {
        "status": "completed",
        "fingerprint": fingerprint,
        "outputs": [str(p) for p in ext_paths],
        "gap_seconds": round(gap, 2),
    }
    return list(ext_paths)



def execute_production(
    plan: ProductionPlan,
    *,
    elevenlabs_api_key: str | None,
    gemini_api_key: str | None,
    elevenlabs_base_url: str = DEFAULT_ELEVENLABS_BASE_URL,
    gemini_base_url: str = DEFAULT_GEMINI_BASE_URL,
    dotenv_map: dict[str, str] | None = None,
    resume: bool = False,
    parallel: bool = True,
    poll_interval_seconds: float = 5.0,
    max_wait_seconds: float = 600.0,
    timeout_seconds: float = 600.0,
    ca_bundle: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute a `ProductionPlan` end-to-end (or print the resolved DAG when `dry_run=True`)."""
    summary_by_stage = {s.stage: s for s in plan.stage_summaries}

    if dry_run:
        print(f"Dry run — Production '{plan.production_name}' ({plan.aspect_ratio})")
        print(f"  Workspace directory : {plan.production_dir}")
        print(f"  Final master video  : {plan.final_output_path}")
        print(f"  Expected timeline   : ~{plan.expected_timeline_seconds:.2f}s")
        for item in plan.stage_summaries:
            state_str = "ENABLED" if item.enabled else "SKIPPED"
            print(f"  - [{item.stage.upper():6s}] {state_str} {json.dumps(item.details)}")
        return {
            "production_name": plan.production_name,
            "dry_run": True,
            "final_video": str(plan.final_output_path),
            "expected_timeline_seconds": plan.expected_timeline_seconds,
            "stages": {
                s.stage: {"enabled": s.enabled, "fingerprint": s.fingerprint, **s.details}
                for s in plan.stage_summaries
            },
        }

    # Validate required API keys up front before launching parallel tasks
    needs_elevenlabs = (
        (plan.tts_config is not None and not (plan.tts_config.get("audio_path") or plan.tts_config.get("existing_path")))
        or (plan.music_config is not None and not (plan.music_config.get("audio_path") or plan.music_config.get("existing_path")))
    )
    if needs_elevenlabs and "api.elevenlabs.io" in elevenlabs_base_url.lower() and not elevenlabs_api_key:
        raise RuntimeError(
            "Missing ElevenLabs API key for TTS/Music stage. Set ELEVENLABS_API_KEY or pass --elevenlabs-api-key."
        )

    needs_gemini = (plan.images_config is not None) or bool(plan.videos_config.get("enabled", True))
    if needs_gemini and "googleapis.com" in gemini_base_url.lower() and not gemini_api_key:
        raise RuntimeError(
            "Missing Gemini API key for Images/Videos stage. Set GEMINI_API_KEY or pass --gemini-api-key."
        )

    plan.production_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = plan.production_dir / "audio"
    images_dir = plan.production_dir / "images"
    clips_dir = plan.production_dir / "clips"

    prior_manifest: dict[str, Any] = {}
    if resume and plan.manifest_path.is_file():
        try:
            prior_manifest = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            prior_manifest = {}
    prior_stages: dict[str, Any] = prior_manifest.get("stages") or {}

    stage_records: dict[str, Any] = {}
    voiceover_path: Path | None = None
    music_path: Path | None = None
    ordered_images: list[Path] = []
    image_registry: dict[str, Path] = {}

    def _can_reuse_single_file(stage_name: str) -> Path | None:
        if not resume:
            return None
        prev = prior_stages.get(stage_name)
        if not isinstance(prev, dict):
            return None
        if prev.get("fingerprint") != summary_by_stage[stage_name].fingerprint:
            return None
        out_p = prev.get("output_path")
        if out_p and Path(out_p).is_file():
            return Path(out_p)
        return None

    def _task_tts() -> Path:
        assert plan.tts_config is not None
        cached = _can_reuse_single_file("tts")
        if cached is not None:
            print(f"[TTS] Reusing cached voiceover (--resume): {cached}")
            return cached
        return _run_tts_stage(
            plan.tts_config,
            base_dir=plan.base_dir,
            audio_dir=audio_dir,
            elevenlabs_api_key=elevenlabs_api_key,
            elevenlabs_base_url=elevenlabs_base_url,
            dotenv_map=dotenv_map or {},
            ca_bundle=ca_bundle,
            timeout_seconds=min(timeout_seconds, 300.0),
        )

    def _task_music() -> Path:
        assert plan.music_config is not None
        cached = _can_reuse_single_file("music")
        if cached is not None:
            print(f"[Music] Reusing cached background score (--resume): {cached}")
            return cached
        return _run_music_stage(
            plan.music_config,
            base_dir=plan.base_dir,
            audio_dir=audio_dir,
            elevenlabs_api_key=elevenlabs_api_key,
            elevenlabs_base_url=elevenlabs_base_url,
            ca_bundle=ca_bundle,
            timeout_seconds=min(timeout_seconds, 300.0),
        )

    def _task_images() -> tuple[list[Path], dict[str, Path]]:
        assert plan.images_config is not None
        if resume:
            prev = prior_stages.get("images")
            if (
                isinstance(prev, dict)
                and prev.get("fingerprint") == summary_by_stage["images"].fingerprint
                and isinstance(prev.get("outputs"), list)
                and prev["outputs"]
                and all(Path(p).is_file() for p in prev["outputs"])
            ):
                cached_list = [Path(p) for p in prev["outputs"]]
                cached_reg = {
                    k: Path(v) for k, v in (prev.get("registry") or {}).items() if Path(v).is_file()
                }
                print(f"[Images] Reusing {len(cached_list)} cached keyframe image(s) (--resume).")
                return cached_list, cached_reg
        return _run_images_stage(
            plan.images_config,
            base_dir=plan.base_dir,
            images_dir=images_dir,
            gemini_api_key=gemini_api_key or "",
            gemini_base_url=gemini_base_url,
            ca_bundle=ca_bundle,
            timeout_seconds=min(timeout_seconds, 300.0),
        )

    # Phase 1: Execute independent upstream tracks (TTS, Music, Images) concurrently or sequentially
    upstream_tasks: dict[str, Any] = {}
    if plan.tts_config is not None:
        upstream_tasks["tts"] = _task_tts
    if plan.music_config is not None:
        upstream_tasks["music"] = _task_music
    if plan.images_config is not None:
        upstream_tasks["images"] = _task_images

    upstream_results: dict[str, Any] = {}
    if upstream_tasks:
        if parallel and len(upstream_tasks) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(upstream_tasks)) as pool:
                fut_to_name = {fn_pool: name for name, fn in upstream_tasks.items() for fn_pool in [pool.submit(fn)]}
                for fut in concurrent.futures.as_completed(fut_to_name):
                    stage_name = fut_to_name[fut]
                    upstream_results[stage_name] = fut.result()
        else:
            for name, fn in upstream_tasks.items():
                upstream_results[name] = fn()

    if "tts" in upstream_results:
        voiceover_path = upstream_results["tts"]
        stage_records["tts"] = {
            "status": "completed",
            "fingerprint": summary_by_stage["tts"].fingerprint,
            "output_path": str(voiceover_path),
        }
    elif resume and isinstance(prior_stages.get("tts"), dict) and prior_stages["tts"].get("output_path"):
        prev_vo = Path(prior_stages["tts"]["output_path"])
        if prev_vo.is_file():
            voiceover_path = prev_vo
            stage_records["tts"] = prior_stages["tts"]

    if "music" in upstream_results:
        music_path = upstream_results["music"]
        stage_records["music"] = {
            "status": "completed",
            "fingerprint": summary_by_stage["music"].fingerprint,
            "output_path": str(music_path),
        }
    elif resume and isinstance(prior_stages.get("music"), dict) and prior_stages["music"].get("output_path"):
        prev_mu = Path(prior_stages["music"]["output_path"])
        if prev_mu.is_file():
            music_path = prev_mu
            stage_records["music"] = prior_stages["music"]

    if "images" in upstream_results:
        ordered_images, image_registry = upstream_results["images"]
        stage_records["images"] = {
            "status": "completed",
            "fingerprint": summary_by_stage["images"].fingerprint,
            "outputs": [str(p) for p in ordered_images],
            "registry": {k: str(v) for k, v in image_registry.items()},
        }
    elif resume and isinstance(prior_stages.get("images"), dict):
        prev_imgs = prior_stages["images"]
        if isinstance(prev_imgs.get("outputs"), list) and all(Path(p).is_file() for p in prev_imgs["outputs"]):
            ordered_images = [Path(p) for p in prev_imgs["outputs"]]
            image_registry = {k: Path(v) for k, v in (prev_imgs.get("registry") or {}).items()}
            stage_records["images"] = prev_imgs

    # Phase 2: Video Clips Generation (wired with generated @image:* keyframes)
    clip_paths: list[Path] = []
    if plan.videos_config.get("enabled", True):
        wired_videos_cfg = _wire_generated_images_into_videos_config(
            plan.videos_config,
            ordered_images=ordered_images,
            image_registry=image_registry,
        )
        wired_fp = _fingerprint_payload(_strip_stitch_only_clip_fields(wired_videos_cfg))
        reused_clips = False
        if resume:
            prev_vid = prior_stages.get("videos")
            if (
                isinstance(prev_vid, dict)
                and prev_vid.get("wired_fingerprint") == wired_fp
                and isinstance(prev_vid.get("outputs"), list)
                and prev_vid["outputs"]
                and all(Path(p).is_file() for p in prev_vid["outputs"])
            ):
                clip_paths = [Path(p) for p in prev_vid["outputs"]]
                print(f"[Videos] Reusing {len(clip_paths)} cached video clip(s) (--resume).")
                reused_clips = True

        if not reused_clips:
            vseries_mod = _load_sibling_module("generate_video_series.py")
            concurrency = int(wired_videos_cfg.get("concurrency") or 1)
            clip_paths = vseries_mod.generate_multi_clip_series(
                wired_videos_cfg,
                base_dir=plan.base_dir,
                default_series_name=f"{plan.production_name}_clips",
                api_key=gemini_api_key or "",
                base_url=gemini_base_url,
                output_dir=clips_dir,
                concurrency=concurrency,
                stitch=False,
                poll_interval_seconds=poll_interval_seconds,
                max_wait_seconds=max_wait_seconds,
                ca_bundle=ca_bundle,
                timeout_seconds=timeout_seconds,
            )

        stage_records["videos"] = {
            "status": "completed",
            "fingerprint": summary_by_stage["videos"].fingerprint,
            "wired_fingerprint": wired_fp,
            "outputs": [str(p) for p in clip_paths],
        }
    elif resume and isinstance(prior_stages.get("videos"), dict):
        prev_vid = prior_stages["videos"]
        if isinstance(prev_vid.get("outputs"), list) and all(Path(p).is_file() for p in prev_vid["outputs"]):
            clip_paths = [Path(p) for p in prev_vid["outputs"]]
            stage_records["videos"] = prev_vid

    # Phase 3: Master Stitch & Multi-Track Audio Mix (`stitch_videos.py`)
    final_video_str: str | None = None
    if plan.stitch_config is not None:
        if not clip_paths:
            if clips_dir.is_dir():
                stitch_mod = _load_sibling_module("stitch_videos.py")
                clip_paths = stitch_mod.discover_clips_in_directory(clips_dir)
            if not clip_paths:
                raise RuntimeError(
                    "Stitch stage requires rendered video clips, but none were produced or found in clips/."
                )

        stitch_mod = _load_sibling_module("stitch_videos.py")
        effective_stitch_cfg = copy.deepcopy(plan.stitch_config)

        # Auto-wire generated TTS voiceover and background music unless explicitly disabled or overridden
        if (
            effective_stitch_cfg.get("include_voiceover", True) is not False
            and not effective_stitch_cfg.get("voiceover_path")
            and not effective_stitch_cfg.get("voiceover")
            and voiceover_path is not None
        ):
            effective_stitch_cfg["voiceover_path"] = str(voiceover_path)

        if (
            effective_stitch_cfg.get("include_music", True) is not False
            and not effective_stitch_cfg.get("music_path")
            and not effective_stitch_cfg.get("music")
            and music_path is not None
        ):
            effective_stitch_cfg["music_path"] = str(music_path)

        stitch_clip_paths = list(clip_paths)
        if (
            str(effective_stitch_cfg.get("extend_mode") or "").lower() == "generate"
            and effective_stitch_cfg.get("extend_to_audio", True) is not False
            and plan.videos_config.get("enabled", True)
        ):
            ext_paths = _run_extension_clips_stage(
                plan=plan,
                clip_paths=clip_paths,
                stitch_cfg=effective_stitch_cfg,
                voiceover_path=(
                    Path(effective_stitch_cfg["voiceover_path"])
                    if effective_stitch_cfg.get("voiceover_path")
                    else None
                ),
                music_path=(
                    Path(effective_stitch_cfg["music_path"])
                    if effective_stitch_cfg.get("music_path")
                    else None
                ),
                prior_stages=prior_stages,
                resume=resume,
                gemini_api_key=gemini_api_key,
                gemini_base_url=gemini_base_url,
                poll_interval_seconds=poll_interval_seconds,
                max_wait_seconds=max_wait_seconds,
                timeout_seconds=timeout_seconds,
                ca_bundle=ca_bundle,
                stage_records=stage_records,
            )
            if ext_paths:
                base_speeds = stitch_mod.resolve_per_clip_speeds(
                    count=len(clip_paths), config_speeds=effective_stitch_cfg.get("clip_speeds")
                )
                effective_stitch_cfg["clip_speeds"] = base_speeds + [1.0] * len(ext_paths)
                stitch_clip_paths = list(clip_paths) + ext_paths

        stitch_plan = stitch_mod.prepare_stitch_plan(
            effective_stitch_cfg,
            base_dir=plan.base_dir,
            script_dir=Path(__file__).resolve().parent,
            default_output_name=f"{plan.production_name}_final",
            explicit_clip_paths=stitch_clip_paths,
            output_override=plan.final_output_path,
            min_clips=1,
        )
        final_path = stitch_mod.execute_stitch_plan(stitch_plan, dry_run=False)
        final_video_str = str(final_path)
        stage_records["stitch"] = {
            "status": "completed",
            "fingerprint": summary_by_stage["stitch"].fingerprint,
            "output_path": final_video_str,
            "manifest_path": str(stitch_plan.manifest_path),
            "total_duration_seconds": stitch_plan.total_duration_seconds,
            "resolved_mode": stitch_plan.resolved_mode,
        }
    elif len(clip_paths) == 1:
        final_video_str = str(clip_paths[0])

    manifest_data: dict[str, Any] = {
        "production_name": plan.production_name,
        "aspect_ratio": plan.aspect_ratio,
        "production_dir": str(plan.production_dir),
        "final_video": final_video_str,
        "voiceover_audio": str(voiceover_path) if voiceover_path else None,
        "music_audio": str(music_path) if music_path else None,
        "keyframe_images": [str(p) for p in ordered_images],
        "video_clips": [str(p) for p in clip_paths],
        "stages": stage_records,
    }
    plan.manifest_path.write_text(
        json.dumps(manifest_data, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Production complete! Master manifest written to: {plan.manifest_path}")
    if final_video_str:
        print(f"Final video output: {final_video_str}")
    return manifest_data


def _parse_stage_csv(raw_values: list[str] | None, flag_name: str) -> set[str] | None:
    if not raw_values:
        return None
    parsed: set[str] = set()
    for token in raw_values:
        for part in token.split(","):
            cleaned = part.strip().lower()
            if not cleaned:
                continue
            if cleaned not in VALID_STAGES:
                raise ValueError(
                    f"Unknown stage '{cleaned}' in {flag_name}. Valid stages: {', '.join(VALID_STAGES)}."
                )
            parsed.add(cleaned)
    return parsed or None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a complete multi-modal video production (TTS + Music + Keyframe Images + "
            "Gemini Omni 1.2 Flash Video Clips + ffmpeg Master Stitch) from a single JSON file."
        )
    )
    parser.add_argument(
        "production_json",
        type=Path,
        help="Path to unified production JSON file (e.g. scripts/sample_production.json).",
    )
    parser.add_argument(
        "--name",
        "--production-name",
        dest="production_name",
        default=None,
        help="Override production_name (determines output/productions/<name>/ subfolder).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Custom production workspace directory (defaults to <json_dir>/output/productions/<name>/).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Explicit output .mp4 path for the final stitched master video.",
    )
    parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="Override aspect_ratio across images and video clips (e.g. 16:9 or 9:16).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Uniform playback speed multiplier applied to all video clips before stitching (e.g. 1.5 or 0.5).",
    )
    parser.add_argument(
        "--speeds",
        nargs="+",
        default=None,
        help=(
            "Per-clip playback speed multipliers before stitching: pass positional values "
            "(e.g. '--speeds 1.0 0.5') or sparse 1-based overrides (e.g. '--speeds 2=0.5')."
        ),
    )
    slowmo_group = parser.add_mutually_exclusive_group()
    slowmo_group.add_argument(
        "--smooth-slowmo",
        dest="smooth_slowmo",
        action="store_true",
        default=None,
        help="Apply optical-flow motion interpolation (ffmpeg minterpolate) on slowed-down clips (speed < 1.0).",
    )
    slowmo_group.add_argument(
        "--no-smooth-slowmo",
        dest="smooth_slowmo",
        action="store_false",
        default=None,
        help="Disable optical-flow motion interpolation on slowed-down clips.",
    )
    parser.add_argument(
        "--extend-mode",
        choices=["hold", "loop", "slow", "generate"],
        default=None,
        help=(
            "When audio is longer than the video clips: 'hold' last frame (default), 'loop' the sequence, "
            "'slow' clips down to fit, or 'generate' extra continuation clips (re-use cached clips with --resume)."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip stages whose output files and config fingerprints already match production_manifest.json.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Run only specific stage(s), comma- or space-separated (tts, music, images, videos, stitch).",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=None,
        help="Skip specific stage(s), comma- or space-separated (e.g. --skip music).",
    )
    exec_group = parser.add_mutually_exclusive_group()
    exec_group.add_argument(
        "--parallel",
        dest="parallel",
        action="store_true",
        default=True,
        help="Run independent upstream tracks (tts, music, images) concurrently (default).",
    )
    exec_group.add_argument(
        "--sequential",
        dest="parallel",
        action="store_false",
        help="Run every stage strictly one after another.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate inputs, @image:* wiring, and print the 5-stage plan without calling APIs or ffmpeg.",
    )
    parser.add_argument(
        "--elevenlabs-api-key",
        default=None,
        help="ElevenLabs API key (defaults to ELEVENLABS_API_KEY env var or local .env).",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=None,
        help="Google Gemini API key (defaults to GEMINI_API_KEY / GOOGLE_API_KEY env var or local .env).",
    )
    parser.add_argument(
        "--elevenlabs-base-url",
        default=os.environ.get("ELEVENLABS_BASE_URL", DEFAULT_ELEVENLABS_BASE_URL),
        help=f"ElevenLabs API base URL (default: {DEFAULT_ELEVENLABS_BASE_URL}).",
    )
    parser.add_argument(
        "--gemini-base-url",
        default=os.environ.get("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL),
        help=f"Google Gemini API base URL (default: {DEFAULT_GEMINI_BASE_URL}).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between async video interaction status polls (default: 5.0).",
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=600.0,
        help="Max seconds to wait per video clip (default: 600).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="HTTP socket timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        default=None,
        help="Optional custom PEM CA bundle file path for TLS verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prod_json_path = args.production_json.expanduser().resolve()
    if not prod_json_path.is_file():
        print(f"Error: Production JSON file not found: {prod_json_path}", file=sys.stderr)
        return 2

    script_dir = Path(__file__).resolve().parent
    base_dir = prod_json_path.parent
    tts_mod = _load_sibling_module("synthesize_tts.py")
    img_series_mod = _load_sibling_module("generate_image_series.py")

    dotenv_map = tts_mod._load_dotenv_values(tts_mod._search_dirs(base_dir, script_dir))
    eleven_key = tts_mod.resolve_setting(
        "ELEVENLABS_API_KEY", args.elevenlabs_api_key, dotenv_map
    )
    gemini_key = img_series_mod.resolve_gemini_api_key(
        args.gemini_api_key, base_dir=base_dir, script_dir=script_dir
    )

    try:
        raw_data = json.loads(prod_json_path.read_text(encoding="utf-8"))
        only_set = _parse_stage_csv(args.only, "--only")
        skip_set = _parse_stage_csv(args.skip, "--skip")
        plan = build_production_plan(
            raw_data,
            base_dir=base_dir,
            default_name=prod_json_path.stem,
            production_name_override=args.production_name,
            output_dir_override=args.output_dir,
            final_output_override=args.output,
            aspect_ratio_override=args.aspect_ratio,
            speed_override=args.speed,
            speeds_override=args.speeds,
            smooth_slowmo_override=args.smooth_slowmo,
            only_stages=only_set,
            skip_stages=skip_set,
        )
        if args.extend_mode is not None and plan.stitch_config is not None:
            plan.stitch_config["extend_mode"] = args.extend_mode
        execute_production(
            plan,
            elevenlabs_api_key=eleven_key,
            gemini_api_key=gemini_key,
            elevenlabs_base_url=args.elevenlabs_base_url,
            gemini_base_url=args.gemini_base_url,
            dotenv_map=dotenv_map,
            resume=args.resume,
            parallel=args.parallel,
            poll_interval_seconds=args.poll_interval,
            max_wait_seconds=args.max_wait,
            timeout_seconds=args.timeout,
            ca_bundle=args.ca_bundle,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
