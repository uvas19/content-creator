#!/usr/bin/env python3
"""Standalone Python 3 script to generate multiple Google Veo video clips in a single command.

Accepts a series of prompts, optional start and/or end reference frames, and per-clip (or shared)
durations — either from a JSON file OR directly from command-line flags in one command — and
generates all clips into `<base_dir>/output/video_series/<series_name>/` alongside `manifest.json`
and an `ffmpeg`-ready `concat_list.txt` (with optional `--stitch` MP4 concatenation).

Zero external dependencies (Python 3 standard library only, with automatic macOS SSL CA & Keychain support).

Supported Single-Command Input Styles:
  1. JSON file with explicit `clips` array (`prompt`, `start_image_path`, `end_image_path`, `duration_seconds`):
       python3 scripts/generate_video_series.py scripts/sample_video_series.json

  2. Auto-pair consecutive `(start, end)` frames from a `generate_image_series.py` folder + prompts:
       python3 scripts/generate_video_series.py \
         --series-name desk_timelapse \
         --frames-dir scripts/output/image_series/studio_day_to_night \
         --prompts "Morning to desk setup" "Afternoon to golden hour" "Golden hour to starry night" \
         --durations 8 8 8

  3. Explicit parallel CLI lists (`none` / `null` / `-` omits a start or end frame for that clip):
       python3 scripts/generate_video_series.py \
         --series-name mixed_clips \
         --prompts "Clip 1 interpolation" "Clip 2 start-only" "Clip 3 text-only" \
         --start-images frame1.png frame2.png none \
         --end-images   frame2.png none       none \
         --durations    8          6          4

  4. True clip-to-clip sequential chaining (`--chain-last-frame` extracts each rendered clip's final
     video frame via `ffmpeg` and feeds it as the `start_image` of the next clip):
       python3 scripts/generate_video_series.py \
         --series-name continuous_shot \
         --chain-last-frame \
         --prompts "Drone enters sunlit atrium" "Glides past waterfall" "Ascends to rooftop sunset" \
         --durations 8 8 8 \
         --stitch
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import mimetypes
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_VIDEO_MODEL_ID = "gemini-omni-1.2-flash"
DEFAULT_VEO_MODEL_ID = DEFAULT_VIDEO_MODEL_ID
VALID_VIDEO_ASPECT_RATIOS = {"16:9", "9:16"}
VALID_VIDEO_RESOLUTIONS = {"360p", "720p", "1080p", "4k"}
_NONE_TOKENS = {"", "none", "null", "nil", "-", "auto"}
_PREV_LAST_FRAME_TOKENS = {
    "@prev_last_frame",
    "prev_last_frame",
    "@previous_last_frame",
    "previous_last_frame",
}
_NO_CHAIN_TOKENS = {
    "no_chain",
    "@no_chain",
    "text_only",
    "@text_only",
}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

_SYSTEM_CA_BUNDLES = (
    "/etc/ssl/cert.pem",  # macOS system root CA bundle
    "/opt/homebrew/etc/ca-certificates/cert.pem",
    "/usr/local/etc/ca-certificates/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)
_MACOS_KEYCHAINS = (
    "/System/Library/Keychains/SystemRootCertificates.keychain",
    "/Library/Keychains/System.keychain",
)


class VideoClipSpec(NamedTuple):
    """Normalized specification for one clip in a multi-clip Veo series."""

    index: int
    prompt: str
    duration_seconds: int
    aspect_ratio: str
    model_id: str
    start_image_raw: str | None = None
    end_image_raw: str | None = None
    resolution: str | None = None
    negative_prompt: str | None = None
    person_generation: str | None = None
    seed: int | None = None
    label: str | None = None
    chain_from_previous: bool = False


def build_ssl_context(ca_bundle: Path | None = None) -> ssl.SSLContext:
    """Build a verified SSLContext loading macOS `/etc/ssl/cert.pem`, `certifi`, and macOS Keychains."""
    if ca_bundle is not None:
        resolved_bundle = ca_bundle.expanduser().resolve()
        if not resolved_bundle.is_file():
            raise FileNotFoundError(f"CA bundle file not found: {resolved_bundle}")
        return ssl.create_default_context(cafile=str(resolved_bundle))

    ctx = ssl.create_default_context()

    try:
        import certifi  # type: ignore[import-not-found]

        certifi_path = certifi.where()
        if certifi_path and Path(certifi_path).is_file():
            ctx.load_verify_locations(cafile=certifi_path)
    except Exception:
        pass

    for candidate in _SYSTEM_CA_BUNDLES:
        if Path(candidate).is_file():
            try:
                ctx.load_verify_locations(cafile=candidate)
                break
            except ssl.SSLError:
                continue

    if sys.platform == "darwin" and Path("/usr/bin/security").is_file():
        existing_keychains = [kc for kc in _MACOS_KEYCHAINS if Path(kc).is_file()]
        if existing_keychains:
            try:
                proc = subprocess.run(
                    ["/usr/bin/security", "find-certificate", "-a", "-p", *existing_keychains],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode == 0 and "-----BEGIN CERTIFICATE-----" in proc.stdout:
                    try:
                        ctx.load_verify_locations(cadata=proc.stdout)
                    except ssl.SSLError:
                        for block in proc.stdout.split("-----END CERTIFICATE-----"):
                            if "-----BEGIN CERTIFICATE-----" in block:
                                try:
                                    ctx.load_verify_locations(
                                        cadata=block + "-----END CERTIFICATE-----\n"
                                    )
                                except ssl.SSLError:
                                    continue
            except Exception:
                pass

    return ctx


def _load_dotenv_values(search_dirs: list[Path]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for directory in reversed(search_dirs):
        env_path = directory / ".env"
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                key, _, val = line.partition("=")
                k = key.strip()
                v = val.strip().strip("'").strip('"')
                if k and v:
                    merged[k] = v
        except OSError:
            continue
    return merged


def resolve_gemini_api_key(
    explicit_key: str | None,
    base_dir: Path,
    script_dir: Path,
) -> str | None:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    cwd = Path.cwd()
    dotenv_map = _load_dotenv_values(
        [
            base_dir,
            cwd,
            cwd / "backend",
            script_dir,
            script_dir.parent,
            script_dir.parent / "backend",
        ]
    )
    return dotenv_map.get("GEMINI_API_KEY") or dotenv_map.get("GOOGLE_API_KEY")


def _slugify_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or "video_series"


def _normalize_optional_frame_token(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text.lower() in _NONE_TOKENS:
        return None
    return text


def _resolve_directory_path(raw_dir: str | Path, base_dir: Path) -> Path:
    cand = Path(raw_dir).expanduser()
    if cand.is_absolute():
        resolved = cand
    else:
        options = [
            (base_dir / cand).resolve(),
            (base_dir / "output" / "image_series" / cand).resolve(),
            (base_dir / "output" / "images" / cand).resolve(),
            cand.resolve(),
        ]
        resolved = next((opt for opt in options if opt.is_dir()), options[0])
    if not resolved.is_dir():
        raise FileNotFoundError(f"Frames directory not found: {resolved}")
    return resolved


def discover_frames_in_dir(frames_dir: Path) -> list[str]:
    """Return sorted image file paths inside `frames_dir` (e.g. `step_01.png`, `step_02.png`, ...)."""
    images = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No image files ({sorted(_IMAGE_EXTENSIONS)}) found in {frames_dir}")
    return [str(p) for p in images]


_INDEXED_FRAME_RE = re.compile(r"^(\d+)=(.*)$")


def _resolve_frame_image_path(
    raw_source: str | Path,
    *,
    base_dir: Path,
    role_label: str,
) -> Path:
    raw_ref = Path(raw_source).expanduser()
    if raw_ref.is_absolute():
        ref_path = raw_ref
    else:
        script_dir = Path(__file__).resolve().parent
        cwd = Path.cwd().resolve()
        candidates: list[Path] = []
        for root in (base_dir.resolve(), script_dir, cwd):
            for cand in (
                (root / raw_ref).resolve(),
                (root / "output" / "images" / raw_ref).resolve(),
                (root / "output" / "image_series" / raw_ref).resolve(),
            ):
                if cand not in candidates:
                    candidates.append(cand)
        direct = raw_ref.resolve()
        if direct not in candidates:
            candidates.append(direct)
        ref_path = next((cand for cand in candidates if cand.is_file()), candidates[0])
    if not ref_path.is_file():
        raise FileNotFoundError(f"{role_label} image file not found: {ref_path}")
    return ref_path


def _encode_veo_frame(image_path: Path) -> dict[str, str]:
    guessed_mime, _ = mimetypes.guess_type(image_path.name)
    return {
        "bytesBase64Encoded": base64.b64encode(image_path.read_bytes()).decode("ascii"),
        "mimeType": guessed_mime or "image/png",
    }


def _expand_durations(raw_durations: list[int] | int | None, count: int, fallback: int = 8) -> list[int]:
    if raw_durations is None:
        return [fallback] * count
    if isinstance(raw_durations, int):
        return [raw_durations] * count
    if len(raw_durations) == 1:
        return [int(raw_durations[0])] * count
    if len(raw_durations) != count:
        raise ValueError(
            f"Expected either 1 shared duration or {count} per-clip durations, got {len(raw_durations)}."
        )
    return [int(d) for d in raw_durations]


def _parse_frame_override_map(
    raw_entries: list[str | None] | None,
    *,
    count: int,
    flag_label: str,
) -> dict[int, str | None] | None:
    """Parse either a full length-`count` list OR sparse `INDEX=PATH` entries (1-based `1..count`)."""
    if not raw_entries:
        return None

    str_entries = ["" if e is None else str(e).strip() for e in raw_entries]
    matches = [_INDEXED_FRAME_RE.match(e) for e in str_entries]
    if all(m is not None for m in matches):
        override_map: dict[int, str | None] = {}
        for m in matches:
            assert m is not None
            clip_idx = int(m.group(1))
            if not (1 <= clip_idx <= count):
                raise ValueError(
                    f"{flag_label} index {clip_idx} is out of range for {count} clip(s) (valid: 1..{count})."
                )
            override_map[clip_idx] = m.group(2).strip()
        return override_map

    if any(m is not None for m in matches):
        raise ValueError(
            f"Do not mix 'INDEX=PATH' entries and positional entries in {flag_label}; "
            f"use either all 'INDEX=PATH' (e.g. '2=frame.png') or {count} positional entries."
        )

    if len(raw_entries) != count:
        raise ValueError(
            f"Expected either {count} {flag_label} entries (use 'none' to omit for a clip) "
            f"or sparse 'INDEX=PATH' entries (e.g. '1=frame.png'), got {len(raw_entries)}."
        )
    return {
        i + 1: (None if raw_entries[i] is None else str(raw_entries[i]).strip())
        for i in range(count)
    }


def _pair_frames_for_prompts(
    *,
    count: int,
    frames: list[str] | None,
    start_images: list[str | None] | None,
    end_images: list[str | None] | None,
) -> tuple[list[str | None], list[str | None]]:
    """Resolve parallel `(starts, ends)` lists of length `count`."""
    if frames is not None and (start_images is not None or end_images is not None):
        raise ValueError("Use either 'frames'/'--frames'/'--frames-dir' OR '--start-images'/'--end-images', not both.")

    if frames is not None:
        clean_frames = [_normalize_optional_frame_token(f) for f in frames]
        if len(clean_frames) == count + 1:
            # N+1 frames for N prompts -> consecutive (frame[i], frame[i+1]) transitions!
            return clean_frames[:-1], clean_frames[1:]
        if len(clean_frames) == count:
            # N frames for N prompts -> each frame[i] is start_image for clip i
            return clean_frames, [None] * count
        raise ValueError(
            f"When pairing {count} prompts with a frames list, provide either {count + 1} frames "
            f"(for start->end transitions) or {count} frames (for start-only clips); got {len(clean_frames)}."
        )

    start_map = _parse_frame_override_map(
        start_images, count=count, flag_label="--start-images"
    )
    end_map = _parse_frame_override_map(
        end_images, count=count, flag_label="--end-images"
    )

    starts = [start_map.get(i + 1) if start_map is not None else None for i in range(count)]
    ends = [end_map.get(i + 1) if end_map is not None else None for i in range(count)]
    return starts, ends


def is_omni_interactions_model(model_id: str) -> bool:
    """Return True when `model_id` uses the Gemini Interactions API (`/v1beta/interactions`)."""
    return not model_id.strip().lower().startswith("veo-")


def normalize_video_model_id(raw_model: str, *, base_url: str = DEFAULT_BASE_URL) -> str:
    """Strip `models/` prefix and auto-migrate retired `veo-*` models on `generativelanguage.googleapis.com`."""
    cleaned = raw_model.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if (
        cleaned.lower().startswith("veo-")
        and "generativelanguage.googleapis.com" in base_url.lower()
    ):
        print(
            f"Note: Model '{cleaned}' was shut down on generativelanguage.googleapis.com; "
            f"automatically routing to '{DEFAULT_VIDEO_MODEL_ID}' via /v1beta/interactions.",
            file=sys.stderr,
        )
        return DEFAULT_VIDEO_MODEL_ID
    return cleaned


def _interactions_api_base(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if "generativelanguage.googleapis.com" in clean.lower() and clean.endswith("/v1"):
        return clean[:-3] + "/v1beta"
    return clean


def _encode_omni_image_item(image_path: Path) -> dict[str, str]:
    guessed_mime, _ = mimetypes.guess_type(image_path.name)
    return {
        "type": "image",
        "mime_type": guessed_mime or "image/png",
        "data": base64.b64encode(image_path.read_bytes()).decode("ascii"),
    }


def parse_video_series_definition(
    raw_data: Any,
    *,
    base_dir: Path,
    default_series_name: str,
    base_url: str = DEFAULT_BASE_URL,
    cli_series_name: str | None = None,
    cli_model_id: str | None = None,
    cli_aspect_ratio: str | None = None,
    cli_resolution: str | None = None,
    cli_durations: list[int] | None = None,
    cli_chain_last_frame: bool | None = None,
    cli_initial_image: str | None = None,
    cli_final_image: str | None = None,
    cli_start_images: list[str] | None = None,
    cli_end_images: list[str] | None = None,
) -> tuple[str, list[VideoClipSpec]]:
    """Normalize any JSON or CLI-constructed multi-clip definition into `(series_name, clips)`."""
    top: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    series_name = _slugify_name(
        str(cli_series_name or top.get("series_name") or default_series_name)
    )

    raw_default_model = str(
        cli_model_id or top.get("model_id") or DEFAULT_VIDEO_MODEL_ID
    ).strip()
    default_model = normalize_video_model_id(raw_default_model, base_url=base_url)
    default_ar = str(cli_aspect_ratio or top.get("aspect_ratio") or "16:9").strip()
    default_dur = int(top.get("duration_seconds") or top.get("duration") or 8)
    default_res = cli_resolution or top.get("resolution")
    default_neg = top.get("negative_prompt")
    default_person = top.get("person_generation")
    series_chain_last_frame = (
        bool(cli_chain_last_frame)
        if cli_chain_last_frame is not None
        else bool(top.get("chain_last_frame", False))
    )
    json_initial_image = (
        top.get("initial_image_path")
        or top.get("first_image_path")
        or top.get("start_image_path")
        or top.get("start_image")
    )
    json_final_image = (
        top.get("final_image_path")
        or top.get("last_image_path")
        or top.get("end_image_path")
        or top.get("end_image")
    )

    # Style A: `{"clips": [...]}` or bare `[ {...}, {...} ]`
    raw_clips_list: list[dict[str, Any]] | None = None
    if isinstance(raw_data, list):
        raw_clips_list = raw_data
    elif isinstance(raw_data, dict) and isinstance(raw_data.get("clips"), list):
        raw_clips_list = raw_data["clips"]

    # Style B: Parallel arrays (`prompts` + optional `frames` / `frames_dir` / `start_images` / `end_images` / `durations`)
    if raw_clips_list is None:
        if not isinstance(raw_data, dict) or not isinstance(raw_data.get("prompts"), list):
            raise ValueError(
                "Video series JSON must contain either a 'clips' array or a 'prompts' array."
            )
        prompts_list = [str(p).strip() for p in raw_data["prompts"]]
        if not prompts_list or any(not p for p in prompts_list):
            raise ValueError("'prompts' must be a non-empty list of non-empty prompt strings.")

        count = len(prompts_list)
        frames_list: list[str] | None = None
        if raw_data.get("frames_dir"):
            resolved_fdir = _resolve_directory_path(raw_data["frames_dir"], base_dir)
            frames_list = discover_frames_in_dir(resolved_fdir)
        elif isinstance(raw_data.get("frames"), list):
            frames_list = [str(f) for f in raw_data["frames"]]

        starts, ends = _pair_frames_for_prompts(
            count=count,
            frames=frames_list,
            start_images=raw_data.get("start_images"),
            end_images=raw_data.get("end_images"),
        )
        durs = _expand_durations(
            cli_durations if cli_durations is not None else raw_data.get("durations"),
            count=count,
            fallback=default_dur,
        )
        raw_clips_list = [
            {
                "prompt": prompts_list[i],
                "start_image_path": starts[i],
                "end_image_path": ends[i],
                "duration_seconds": durs[i],
            }
            for i in range(count)
        ]

    if not raw_clips_list:
        raise ValueError("Video series must contain at least 1 clip.")

    total_clips = len(raw_clips_list)
    duration_overrides = (
        _expand_durations(cli_durations, count=total_clips, fallback=default_dur)
        if cli_durations is not None
        else None
    )
    cli_start_override_map = _parse_frame_override_map(
        cli_start_images, count=total_clips, flag_label="--start-images"
    )
    cli_end_override_map = _parse_frame_override_map(
        cli_end_images, count=total_clips, flag_label="--end-images"
    )

    specs: list[VideoClipSpec] = []
    for idx, item in enumerate(raw_clips_list, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Clip #{idx} must be a JSON object.")
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(f"Clip #{idx} is missing a non-empty 'prompt'.")

        ar = str(cli_aspect_ratio or item.get("aspect_ratio") or default_ar).strip()
        if ar not in VALID_VIDEO_ASPECT_RATIOS:
            raise ValueError(
                f"Clip #{idx} has unsupported aspect_ratio '{ar}'. Choose from {sorted(VALID_VIDEO_ASPECT_RATIOS)}."
            )

        raw_m = str(cli_model_id or item.get("model_id") or default_model).strip()
        clip_model = normalize_video_model_id(raw_m, base_url=base_url)
        use_omni = is_omni_interactions_model(clip_model)

        raw_dur_val = (
            duration_overrides[idx - 1]
            if duration_overrides is not None
            else (item.get("duration_seconds") or item.get("duration") or default_dur)
        )
        if isinstance(raw_dur_val, str) and raw_dur_val.strip().lower().endswith("s"):
            dur = int(raw_dur_val.strip()[:-1])
        else:
            dur = int(raw_dur_val)

        if use_omni:
            if not (3 <= dur <= 15):
                raise ValueError(
                    f"Clip #{idx} duration_seconds ({dur}) for {clip_model} must be between 3 and 15."
                )
        else:
            if not (4 <= dur <= 16):
                raise ValueError(f"Clip #{idx} duration_seconds ({dur}) must be between 4 and 16.")

        res_raw = cli_resolution or item.get("resolution") or default_res
        res = str(res_raw).strip() if res_raw else None
        if res and res not in VALID_VIDEO_RESOLUTIONS:
            raise ValueError(
                f"Clip #{idx} has unsupported resolution '{res}'. Choose from {sorted(VALID_VIDEO_RESOLUTIONS)}."
            )

        # Resolve raw start token (CLI --start-images > CLI --initial-image on Clip #1 > clip JSON > top-level JSON on Clip #1)
        if cli_start_override_map is not None and idx in cli_start_override_map:
            raw_start_candidate: Any = cli_start_override_map[idx]
        elif idx == 1 and cli_initial_image is not None:
            raw_start_candidate = cli_initial_image
        else:
            raw_start_candidate = (
                item.get("start_image_path")
                or item.get("start_image")
                or item.get("first_frame_path")
                or item.get("reference_image_path")
            )
            if idx == 1 and raw_start_candidate is None and json_initial_image is not None:
                raw_start_candidate = json_initial_image

        raw_start_text = "" if raw_start_candidate is None else str(raw_start_candidate).strip()
        raw_start_lower = raw_start_text.lower()

        explicit_no_chain = False
        explicit_prev_token = False
        if raw_start_lower in _NO_CHAIN_TOKENS:
            start_raw = None
            explicit_no_chain = True
        elif raw_start_lower in _PREV_LAST_FRAME_TOKENS:
            if idx == 1:
                raise ValueError(
                    "Clip #1 cannot reference the previous clip's last frame (it is the first clip)."
                )
            start_raw = None
            explicit_prev_token = True
        else:
            start_raw = _normalize_optional_frame_token(raw_start_candidate)

        item_use_prev = item.get("use_previous_last_frame")
        if item_use_prev is True and idx == 1:
            raise ValueError("Clip #1 cannot set 'use_previous_last_frame': true.")

        if idx == 1:
            chain_from_previous = False
        elif explicit_no_chain:
            chain_from_previous = False
        elif explicit_prev_token:
            chain_from_previous = True
        elif start_raw is not None:
            chain_from_previous = False
        elif item_use_prev is True:
            chain_from_previous = True
        elif item_use_prev is False:
            chain_from_previous = False
        else:
            chain_from_previous = bool(series_chain_last_frame)

        # Resolve raw end token (CLI --end-images > CLI --final-image on Clip #K > clip JSON > top-level JSON on Clip #K)
        if cli_end_override_map is not None and idx in cli_end_override_map:
            raw_end_candidate: Any = cli_end_override_map[idx]
        elif idx == total_clips and cli_final_image is not None:
            raw_end_candidate = cli_final_image
        else:
            raw_end_candidate = (
                item.get("end_image_path")
                or item.get("end_image")
                or item.get("last_frame_path")
            )
            if idx == total_clips and raw_end_candidate is None and json_final_image is not None:
                raw_end_candidate = json_final_image

        end_raw = _normalize_optional_frame_token(raw_end_candidate)
        if use_omni and (start_raw is not None or chain_from_previous) and end_raw is not None and dur > 10:
            raise ValueError(
                f"Clip #{idx} uses both start and end frames on {clip_model}, which supports durations "
                f"from 3 to 10 seconds (got {dur}s)."
            )

        label_raw = item.get("name") or item.get("label")
        label = _slugify_name(str(label_raw)) if label_raw else None

        specs.append(
            VideoClipSpec(
                index=idx,
                prompt=prompt,
                duration_seconds=dur,
                aspect_ratio=ar,
                model_id=clip_model,
                start_image_raw=start_raw,
                end_image_raw=end_raw,
                resolution=res,
                negative_prompt=str(item["negative_prompt"])
                if item.get("negative_prompt")
                else (str(default_neg) if default_neg else None),
                person_generation=str(item["person_generation"])
                if item.get("person_generation")
                else (str(default_person) if default_person else None),
                seed=int(item["seed"]) if item.get("seed") is not None else None,
                label=label,
                chain_from_previous=chain_from_previous,
            )
        )

    return series_name, specs


def build_clip_veo_payload(
    spec: VideoClipSpec,
    *,
    base_dir: Path,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Build `(api_payload, resolved_start_path, resolved_end_path)` for `spec` (Omni or Vertex Veo)."""
    resolved_start: Path | None = None
    resolved_end: Path | None = None

    if spec.start_image_raw:
        resolved_start = _resolve_frame_image_path(
            spec.start_image_raw,
            base_dir=base_dir,
            role_label=f"Clip #{spec.index} start frame",
        )
    if spec.end_image_raw:
        resolved_end = _resolve_frame_image_path(
            spec.end_image_raw,
            base_dir=base_dir,
            role_label=f"Clip #{spec.index} end frame",
        )

    if is_omni_interactions_model(spec.model_id):
        effective_prompt = (
            f"{spec.prompt}\nAvoid: {spec.negative_prompt}"
            if spec.negative_prompt
            else spec.prompt
        )
        response_format: dict[str, Any] = {
            "type": "video",
            "aspect_ratio": spec.aspect_ratio,
            "duration": f"{spec.duration_seconds}s",
        }
        if spec.resolution:
            response_format["resolution"] = spec.resolution

        generation_config: dict[str, Any] = {}
        if spec.seed is not None:
            generation_config["seed"] = spec.seed

        if resolved_start is not None and resolved_end is not None:
            input_payload: Any = [
                _encode_omni_image_item(resolved_start),
                _encode_omni_image_item(resolved_end),
                {"type": "text", "text": effective_prompt},
            ]
            generation_config["video_config"] = {"task": "image_to_video"}
        elif resolved_start is not None:
            input_payload = [
                _encode_omni_image_item(resolved_start),
                {"type": "text", "text": effective_prompt},
            ]
            generation_config["video_config"] = {"task": "image_to_video"}
        elif resolved_end is not None:
            end_guided_prompt = (
                f"{effective_prompt}\n"
                "Animate the scene so the final frame lands seamlessly on the provided reference image."
            )
            input_payload = [
                _encode_omni_image_item(resolved_end),
                {"type": "text", "text": end_guided_prompt},
            ]
        else:
            input_payload = effective_prompt

        omni_payload: dict[str, Any] = {
            "model": spec.model_id,
            "input": input_payload,
            "response_format": response_format,
        }
        if generation_config:
            omni_payload["generation_config"] = generation_config
        return omni_payload, resolved_start, resolved_end

    # Vertex / legacy Veo `:predictLongRunning` schema
    instance: dict[str, Any] = {"prompt": spec.prompt}
    if resolved_start is not None:
        instance["image"] = _encode_veo_frame(resolved_start)
    if resolved_end is not None:
        instance["lastFrame"] = _encode_veo_frame(resolved_end)

    parameters: dict[str, Any] = {
        "aspectRatio": spec.aspect_ratio,
        "durationSeconds": spec.duration_seconds,
    }
    if spec.resolution:
        parameters["resolution"] = spec.resolution
    if spec.negative_prompt:
        parameters["negativePrompt"] = spec.negative_prompt
    if spec.person_generation:
        parameters["personGeneration"] = spec.person_generation
    if spec.seed is not None:
        parameters["seed"] = spec.seed

    return {"instances": [instance], "parameters": parameters}, resolved_start, resolved_end


def format_http_error(exc: urllib.error.HTTPError) -> str:
    raw_body = ""
    try:
        raw_body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        pass
    lines = [f"Google Video API returned HTTP {exc.code} ({exc.reason})."]
    if raw_body:
        lines.append(f"  Response: {raw_body[:600]}")
    if exc.code == 404 and "veo-" in raw_body.lower():
        lines.append(
            f"  Hint: All 'veo-*' models were shut down on generativelanguage.googleapis.com; "
            f"use '{DEFAULT_VIDEO_MODEL_ID}' instead."
        )
    return "\n".join(lines)


def _http_json(
    method: str,
    url: str,
    *,
    api_key: str,
    ssl_ctx: ssl.SSLContext,
    payload: dict[str, Any] | None = None,
    timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"x-goog-api-key": api_key}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(format_http_error(exc)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {url}: {exc.reason}") from exc


def _download_video_uri(
    uri: str,
    *,
    api_key: str,
    ssl_ctx: ssl.SSLContext,
    timeout_seconds: float,
) -> bytes:
    req = urllib.request.Request(uri, headers={"x-goog-api-key": api_key}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            chunks: list[bytes] = []
            while True:
                block = resp.read(65_536)
                if not block:
                    break
                chunks.append(block)
            return b"".join(chunks)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(format_http_error(exc)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error downloading video URI {uri}: {exc.reason}") from exc


def extract_omni_interaction_video_bytes(
    interaction_data: dict[str, Any],
    *,
    api_key: str,
    ssl_ctx: ssl.SSLContext,
    timeout_seconds: float,
) -> bytes:
    """Extract MP4 bytes from a completed `/v1beta/interactions` response (`steps[*].content[*]`)."""
    steps = interaction_data.get("steps") or []
    text_messages: list[str] = []

    ordered_steps = [
        *[s for s in steps if isinstance(s, dict) and s.get("type") == "model_output"],
        *[s for s in steps if isinstance(s, dict) and s.get("type") != "model_output"],
    ]
    for step in ordered_steps:
        content_items = step.get("content") or []
        if not isinstance(content_items, list):
            continue
        for item in content_items:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").lower()
            mime_type = str(item.get("mime_type") or item.get("mimeType") or "").lower()
            if item_type == "video" or mime_type.startswith("video/"):
                b64_data = item.get("data") or item.get("bytesBase64Encoded")
                if b64_data:
                    return base64.b64decode(b64_data)
                uri = item.get("uri")
                if uri:
                    return _download_video_uri(
                        str(uri),
                        api_key=api_key,
                        ssl_ctx=ssl_ctx,
                        timeout_seconds=timeout_seconds,
                    )
            elif step.get("type") == "model_output" and item_type == "text" and item.get("text"):
                text_messages.append(str(item["text"]).strip())

    output_video = interaction_data.get("output_video")
    if isinstance(output_video, dict):
        if output_video.get("data"):
            return base64.b64decode(output_video["data"])
        if output_video.get("uri"):
            return _download_video_uri(
                str(output_video["uri"]),
                api_key=api_key,
                ssl_ctx=ssl_ctx,
                timeout_seconds=timeout_seconds,
            )

    detail = f" Model message: {' '.join(text_messages)}" if text_messages else ""
    raise RuntimeError(
        f"Gemini Omni interaction completed without video output.{detail} "
        f"Raw response: {json.dumps(interaction_data)[:500]}"
    )


def extract_veo_video_bytes(
    op_data: dict[str, Any],
    *,
    api_key: str,
    ssl_ctx: ssl.SSLContext,
    timeout_seconds: float,
) -> bytes:
    if "steps" in op_data or op_data.get("object") == "interaction":
        return extract_omni_interaction_video_bytes(
            op_data,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            timeout_seconds=timeout_seconds,
        )

    response = op_data.get("response") or {}
    gen_resp = response.get("generateVideoResponse") or response
    samples = gen_resp.get("generatedSamples") or gen_resp.get("videos") or []
    if not samples:
        rai_reasons = gen_resp.get("raiMediaFilteredReasons")
        if rai_reasons:
            raise RuntimeError(f"Filtered generated video due to safety policy: {rai_reasons}")
        raise RuntimeError(
            f"Video operation completed without video samples: {json.dumps(op_data)[:500]}"
        )

    first = samples[0]
    video_obj = first.get("video") if isinstance(first, dict) and "video" in first else first
    if not isinstance(video_obj, dict):
        raise RuntimeError(f"Unexpected video sample format: {first!r}")

    if video_obj.get("bytesBase64Encoded"):
        return base64.b64decode(video_obj["bytesBase64Encoded"])

    uri = video_obj.get("uri")
    if uri:
        return _download_video_uri(
            str(uri),
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            timeout_seconds=timeout_seconds,
        )

    raise RuntimeError("Video sample did not include 'bytesBase64Encoded' or 'uri'.")


def extract_last_video_frame(video_path: Path, output_png_path: Path) -> Path:
    """Extract the exact final decoded video frame of `video_path` as a lossless PNG.

    Uses `ffprobe -count_frames` + `ffmpeg -vf select=eq(n\\,LAST)` when `ffprobe` is available
    for exact last-frame precision, falling back to `ffmpeg -sseof -1.0 ... -update 1`.
    """
    resolved_video = video_path.expanduser().resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Video clip not found for last-frame extraction: {resolved_video}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "Required tool 'ffmpeg' was not found on PATH (needed for --chain-last-frame to extract "
            "each clip's final video frame). Install ffmpeg first (e.g. 'brew install ffmpeg' on macOS "
            "or 'sudo apt-get install ffmpeg' on Ubuntu)."
        )

    resolved_png = output_png_path.expanduser().resolve()
    resolved_png.parent.mkdir(parents=True, exist_ok=True)
    if resolved_png.exists():
        resolved_png.unlink()

    # Strategy 1: Exact frame index via ffprobe -count_frames
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is not None:
        probe_proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "json",
                str(resolved_video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe_proc.returncode == 0:
            try:
                probe_data = json.loads(probe_proc.stdout or "{}")
                streams = probe_data.get("streams") or []
                raw_count = streams[0].get("nb_read_frames") if streams else None
                total_frames = int(raw_count) if raw_count is not None else 0
            except (ValueError, TypeError, IndexError, json.JSONDecodeError):
                total_frames = 0

            if total_frames >= 1:
                last_idx = total_frames - 1
                sel_proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(resolved_video),
                        "-vf",
                        f"select=eq(n\\,{last_idx})",
                        "-frames:v",
                        "1",
                        str(resolved_png),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if (
                    sel_proc.returncode == 0
                    and resolved_png.is_file()
                    and resolved_png.stat().st_size > 0
                ):
                    return resolved_png

    # Strategy 2: Fallback decode of final second with -update 1 (overwrites up to literal final frame)
    for seek_args in (["-sseof", "-1.0"], []):
        fallback_proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *seek_args,
                "-i",
                str(resolved_video),
                "-fps_mode",
                "passthrough",
                "-update",
                "1",
                str(resolved_png),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if (
            fallback_proc.returncode == 0
            and resolved_png.is_file()
            and resolved_png.stat().st_size > 0
        ):
            return resolved_png

    raise RuntimeError(
        f"Failed to extract final video frame from {resolved_video} using ffmpeg."
    )


def _frame_mode_label(has_start: bool, has_end: bool) -> str:
    if has_start and has_end:
        return "start+end interpolation"
    if has_start:
        return "start-frame"
    if has_end:
        return "end-frame"
    return "text-to-video"


def _render_single_clip(
    spec: VideoClipSpec,
    *,
    total_clips: int,
    pad_width: int,
    base_dir: Path,
    series_out_dir: Path,
    api_key: str,
    base_url: str,
    ssl_ctx: ssl.SSLContext,
    poll_interval_seconds: float,
    max_wait_seconds: float,
    timeout_seconds: float,
    chained_start_frame_override: Path | None = None,
) -> dict[str, Any]:
    chained_used = False
    effective_spec = spec
    if (
        spec.chain_from_previous
        and chained_start_frame_override is not None
        and not spec.start_image_raw
    ):
        effective_spec = spec._replace(start_image_raw=str(chained_start_frame_override))
        chained_used = True

    payload, resolved_start, resolved_end = build_clip_veo_payload(
        effective_spec, base_dir=base_dir
    )
    mode = _frame_mode_label(resolved_start is not None, resolved_end is not None)
    prefix = f"[Clip {spec.index}/{total_clips}]"
    chain_note = " [chained from previous clip's last frame]" if chained_used else ""

    if is_omni_interactions_model(effective_spec.model_id):
        interactions_base = _interactions_api_base(base_url)
        create_url = f"{interactions_base}/interactions"
        print(
            f"  {prefix} Starting ({mode}, duration={spec.duration_seconds}s, "
            f"model={effective_spec.model_id}){chain_note} ..."
        )
        interaction_data = _http_json(
            "POST",
            create_url,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
        operation_name = str(interaction_data.get("id") or f"interaction-{spec.index}")
        status = str(interaction_data.get("status") or "completed").lower()

        started = time.monotonic()
        deadline = started + max_wait_seconds
        while status in {"in_progress", "pending", "processing", "queued"}:
            if not interaction_data.get("id"):
                raise RuntimeError(
                    f"{prefix} Interaction returned status='{status}' without an 'id': "
                    f"{json.dumps(interaction_data)[:400]}"
                )
            elapsed = time.monotonic() - started
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{prefix} Interaction '{operation_name}' timed out after {max_wait_seconds:.0f}s."
                )
            print(f"  {prefix} Polling '{operation_name}' (status={status}, {elapsed:.0f}s elapsed) ...")
            if poll_interval_seconds > 0:
                time.sleep(poll_interval_seconds)
            interaction_data = _http_json(
                "GET",
                f"{interactions_base}/interactions/{urllib.parse.quote(operation_name, safe='-_')}",
                api_key=api_key,
                ssl_ctx=ssl_ctx,
                timeout_seconds=timeout_seconds,
            )
            status = str(interaction_data.get("status") or "completed").lower()

        if status in {"failed", "cancelled", "canceled"} or "error" in interaction_data:
            err = interaction_data.get("error")
            msg = err.get("message") if isinstance(err, dict) else (str(err) if err else status)
            raise RuntimeError(f"{prefix} Gemini Omni interaction failed: {msg}")

        video_bytes = extract_omni_interaction_video_bytes(
            interaction_data,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            timeout_seconds=timeout_seconds,
        )
    else:
        clean_base = base_url.rstrip("/")
        encoded_model = urllib.parse.quote(spec.model_id, safe="-_.")
        start_url = f"{clean_base}/models/{encoded_model}:predictLongRunning"

        print(
            f"  {prefix} Starting ({mode}, duration={spec.duration_seconds}s, model={spec.model_id}){chain_note} ..."
        )
        start_data = _http_json(
            "POST",
            start_url,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
        operation_name = str(start_data.get("name") or "")
        if not operation_name:
            raise RuntimeError(
                f"{prefix} Veo did not return an operation name: {json.dumps(start_data)[:400]}"
            )

        poll_url = f"{clean_base}/{operation_name.lstrip('/')}"
        started = time.monotonic()
        deadline = started + max_wait_seconds
        op_data: dict[str, Any] = {}

        while True:
            op_data = _http_json(
                "GET",
                poll_url,
                api_key=api_key,
                ssl_ctx=ssl_ctx,
                timeout_seconds=timeout_seconds,
            )
            if op_data.get("done"):
                break
            elapsed = time.monotonic() - started
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{prefix} Veo operation '{operation_name}' timed out after {max_wait_seconds:.0f}s."
                )
            print(f"  {prefix} Polling '{operation_name}' ({elapsed:.0f}s elapsed) ...")
            if poll_interval_seconds > 0:
                time.sleep(poll_interval_seconds)

        if "error" in op_data:
            err = op_data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"{prefix} Veo operation failed: {msg}")

        video_bytes = extract_veo_video_bytes(
            op_data,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            timeout_seconds=timeout_seconds,
        )

    num_str = str(spec.index).zfill(pad_width)
    filename = f"clip_{num_str}_{spec.label}.mp4" if spec.label else f"clip_{num_str}.mp4"
    clip_path = series_out_dir / filename
    clip_path.write_bytes(video_bytes)

    print(f"  {prefix} Saved {clip_path} ({len(video_bytes):,} bytes)")
    return {
        "clip": spec.index,
        "name": spec.label,
        "prompt": spec.prompt,
        "mode": mode,
        "chained_from_previous_clip": chained_used,
        "duration_seconds": spec.duration_seconds,
        "aspect_ratio": spec.aspect_ratio,
        "model_id": spec.model_id,
        "start_image": str(resolved_start) if resolved_start is not None else None,
        "end_image": str(resolved_end) if resolved_end is not None else None,
        "extracted_last_frame": None,
        "output_video": str(clip_path),
        "filename": filename,
        "bytes": len(video_bytes),
        "operation_name": operation_name,
    }


def generate_multi_clip_series(
    raw_data: Any,
    *,
    base_dir: Path,
    default_series_name: str,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    series_name_override: str | None = None,
    model_id: str | None = None,
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    durations: list[int] | None = None,
    chain_last_frame: bool | None = None,
    initial_image: str | None = None,
    final_image: str | None = None,
    start_images: list[str] | None = None,
    end_images: list[str] | None = None,
    output_dir: Path | None = None,
    concurrency: int = 1,
    stitch: bool = False,
    poll_interval_seconds: float = 5.0,
    max_wait_seconds: float = 600.0,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 600.0,
) -> list[Path]:
    """Generate all K video clips in a single run, writing clips, `concat_list.txt`, and `manifest.json`."""
    if isinstance(raw_data, dict) and (
        raw_data.get("frames") is not None or raw_data.get("frames_dir") is not None
    ) and (start_images is not None or end_images is not None):
        raise ValueError(
            "Use either 'frames'/'--frames'/'--frames-dir' OR '--start-images'/'--end-images', not both."
        )

    series_name, specs = parse_video_series_definition(
        raw_data,
        base_dir=base_dir,
        default_series_name=default_series_name,
        base_url=base_url,
        cli_series_name=series_name_override,
        cli_model_id=model_id,
        cli_aspect_ratio=aspect_ratio,
        cli_resolution=resolution,
        cli_durations=durations,
        cli_chain_last_frame=chain_last_frame,
        cli_initial_image=initial_image,
        cli_final_image=final_image,
        cli_start_images=start_images,
        cli_end_images=end_images,
    )

    requires_chaining = any(s.chain_from_previous for s in specs)
    if requires_chaining and shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "Required tool 'ffmpeg' was not found on PATH (needed for --chain-last-frame to extract "
            "each clip's final video frame). Install ffmpeg first (e.g. 'brew install ffmpeg' on macOS "
            "or 'sudo apt-get install ffmpeg' on Ubuntu)."
        )

    resolved_series_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else (base_dir.resolve() / "output" / "video_series" / series_name)
    )
    resolved_series_dir.mkdir(parents=True, exist_ok=True)
    ssl_ctx = build_ssl_context(ca_bundle)

    total = len(specs)
    pad_width = max(2, len(str(total)))
    if requires_chaining and concurrency > 1:
        print(
            "Note: Sequential last-frame chaining is active; forcing concurrency=1 so each clip "
            "waits for the previous clip's final rendered frame."
        )
        workers = 1
    else:
        workers = max(1, min(concurrency, total))

    print(
        f"Generating {total} video clip(s) for series '{series_name}' "
        f"(concurrency={workers}, chain_last_frame={requires_chaining}) -> {resolved_series_dir}"
    )

    results_by_idx: dict[int, dict[str, Any]] = {}
    if workers == 1:
        prev_extracted_frame: Path | None = None
        extracted_frames_dir = resolved_series_dir / "extracted_frames"
        for pos, spec in enumerate(specs):
            res = _render_single_clip(
                spec,
                total_clips=total,
                pad_width=pad_width,
                base_dir=base_dir,
                series_out_dir=resolved_series_dir,
                api_key=api_key,
                base_url=base_url,
                ssl_ctx=ssl_ctx,
                poll_interval_seconds=poll_interval_seconds,
                max_wait_seconds=max_wait_seconds,
                timeout_seconds=timeout_seconds,
                chained_start_frame_override=(
                    prev_extracted_frame if spec.chain_from_previous else None
                ),
            )

            next_needs_last_frame = (pos + 1 < total) and specs[pos + 1].chain_from_previous
            if next_needs_last_frame:
                clip_file = Path(res["output_video"])
                extracted_png = extracted_frames_dir / f"{clip_file.stem}_last_frame.png"
                extract_last_video_frame(clip_file, extracted_png)
                res["extracted_last_frame"] = str(extracted_png)
                prev_extracted_frame = extracted_png
                print(
                    f"  [Clip {spec.index}/{total}] Extracted final frame for next clip -> {extracted_png}"
                )
            else:
                prev_extracted_frame = None

            results_by_idx[spec.index] = res
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    _render_single_clip,
                    spec,
                    total_clips=total,
                    pad_width=pad_width,
                    base_dir=base_dir,
                    series_out_dir=resolved_series_dir,
                    api_key=api_key,
                    base_url=base_url,
                    ssl_ctx=ssl_ctx,
                    poll_interval_seconds=poll_interval_seconds,
                    max_wait_seconds=max_wait_seconds,
                    timeout_seconds=timeout_seconds,
                ): spec.index
                for spec in specs
            }
            for fut in concurrent.futures.as_completed(future_map):
                idx = future_map[fut]
                results_by_idx[idx] = fut.result()

    ordered_results = [results_by_idx[i] for i in range(1, total + 1)]
    saved_paths = [Path(r["output_video"]) for r in ordered_results]

    # Write ffmpeg-compatible concat_list.txt for one-command stitching
    concat_list_path = resolved_series_dir / "concat_list.txt"
    concat_lines = [f"file '{r['filename']}'" for r in ordered_results]
    concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    stitched_output_path: Path | None = None
    if stitch and len(saved_paths) > 1:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            print(
                "Note: --stitch requested, but 'ffmpeg' was not found on PATH. "
                f"You can stitch manually anytime via: ffmpeg -f concat -safe 0 -i {concat_list_path} -c copy stitched.mp4",
                file=sys.stderr,
            )
        else:
            stitched_output_path = resolved_series_dir / f"{series_name}_stitched.mp4"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list_path),
                    "-c",
                    "copy",
                    str(stitched_output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"Stitched master video written to: {stitched_output_path}")

    manifest_path = resolved_series_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "series_name": series_name,
                "total_clips": total,
                "total_duration_seconds": sum(r["duration_seconds"] for r in ordered_results),
                "chain_last_frame": requires_chaining,
                "output_dir": str(resolved_series_dir),
                "concat_list": str(concat_list_path),
                "stitched_video": str(stitched_output_path) if stitched_output_path else None,
                "clips": ordered_results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Completed {total} clip(s)! Manifest written to: {manifest_path}")
    return saved_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate multiple Google Gemini Omni 1.2 Flash (or Vertex Veo) video clips in a single "
            "command from prompts, optional start/end reference frames, sequential last-frame chaining, and durations."
        )
    )
    parser.add_argument(
        "request_json",
        nargs="?",
        type=Path,
        default=None,
        help="Path to JSON file defining 'clips' or 'prompts' (optional when --prompts is passed).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Pass K clip prompts directly on the command line (Prompt1 Prompt2 ... PromptK).",
    )
    parser.add_argument(
        "--start-images",
        nargs="+",
        default=None,
        help=(
            "Optional per-clip starting frame paths: pass either K positional entries "
            "(e.g. 'open.png none cut.png') or sparse 'INDEX=PATH' overrides (e.g. '1=open.png 3=cut.png'). "
            "Tokens: 'none'/'auto' omits (or chains when --chain-last-frame is active), "
            "'prev_last_frame' forces chaining for that clip, 'no_chain' skips chaining on that clip."
        ),
    )
    parser.add_argument(
        "--end-images",
        nargs="+",
        default=None,
        help=(
            "Optional per-clip ending target frame paths: pass either K positional entries "
            "(e.g. 'none mid.png end.png') or sparse 'INDEX=PATH' overrides (e.g. '2=mid.png 3=end.png')."
        ),
    )
    parser.add_argument(
        "--initial-image",
        "--first-image",
        "--start-image",
        dest="initial_image",
        default=None,
        help="Optional starting frame image for Clip #1.",
    )
    parser.add_argument(
        "--final-image",
        "--last-image",
        "--end-image",
        dest="final_image",
        default=None,
        help="Optional target ending frame image for Clip #K (the final clip in the series).",
    )
    chain_group = parser.add_mutually_exclusive_group()
    chain_group.add_argument(
        "--chain-last-frame",
        dest="chain_last_frame",
        action="store_true",
        default=None,
        help=(
            "Sequentially extract the final rendered video frame of each clip via ffmpeg and "
            "use it as the starting frame of the next clip (unless overridden by a clip's start image)."
        ),
    )
    chain_group.add_argument(
        "--no-chain-last-frame",
        dest="chain_last_frame",
        action="store_false",
        default=None,
        help="Disable automatic clip-to-clip last-frame extraction.",
    )
    parser.add_argument(
        "--frames",
        nargs="+",
        default=None,
        help=(
            "Auto-pair K+1 ordered frames into K consecutive (start, end) transitions "
            "(or K frames into K start-only clips)."
        ),
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Auto-discover sorted images in a folder (e.g. output/image_series/<name>/) and pair with --prompts.",
    )
    parser.add_argument(
        "--durations",
        nargs="+",
        type=int,
        default=None,
        help="Either 1 shared duration (e.g. --durations 8) or K per-clip durations (3..15s on Omni 1.2 Flash; 3..10s when interpolating start+end).",
    )
    parser.add_argument(
        "--series-name",
        default=None,
        help="Name for the dedicated output folder under output/video_series/<series_name>/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit output folder (defaults to <base_dir>/output/video_series/<series_name>/).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help=f"Override video model_id (default: {DEFAULT_VIDEO_MODEL_ID}).",
    )
    parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="Override aspect_ratio for all clips (16:9 or 9:16).",
    )
    parser.add_argument(
        "--resolution",
        default=None,
        help="Optional output resolution for all clips (360p, 720p, 1080p, or 4k).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of video clip requests to run in parallel (default: 1; forced to 1 when chaining).",
    )
    parser.add_argument(
        "--stitch",
        action="store_true",
        help="If ffmpeg is installed on PATH, also concatenate all generated clips into <series_name>_stitched.mp4.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between status polls when running async operations (default: 5).",
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=600.0,
        help="Maximum seconds to wait per clip operation (default: 600).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Google Gemini API key (defaults to GEMINI_API_KEY / GOOGLE_API_KEY env var or .env).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("GEMINI_BASE_URL", DEFAULT_BASE_URL),
        help=f"Google Generative Language API base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        default=None,
        help="Optional custom PEM CA bundle file path for TLS verification.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP timeout in seconds (default: 600, recommended for Omni 1.2 Flash video).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.request_json is None and not args.prompts:
        print(
            "Error: Provide either a JSON file path (e.g. scripts/sample_video_series.json) "
            "or --prompts 'Clip 1 prompt' 'Clip 2 prompt' ...",
            file=sys.stderr,
        )
        return 2

    script_dir = Path(__file__).resolve().parent
    if args.request_json is not None:
        resolved_json = args.request_json.expanduser().resolve()
        if not resolved_json.is_file():
            print(f"Error: Video series JSON file not found: {resolved_json}", file=sys.stderr)
            return 1
        base_dir = resolved_json.parent
        default_series_name = resolved_json.stem
        try:
            raw_data: Any = json.loads(resolved_json.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Error reading JSON file {resolved_json}: {exc}", file=sys.stderr)
            return 1
    else:
        base_dir = Path.cwd().resolve()
        default_series_name = "veo_series"
        raw_data = {}

    if args.prompts is not None:
        base_obj = dict(raw_data) if isinstance(raw_data, dict) else {}
        base_obj.pop("clips", None)
        base_obj["prompts"] = list(args.prompts)
        if args.frames_dir is not None:
            base_obj["frames_dir"] = str(args.frames_dir)
        elif args.frames is not None:
            base_obj["frames"] = list(args.frames)
        else:
            base_obj.pop("frames_dir", None)
            base_obj.pop("frames", None)
        raw_data = base_obj

    api_key = resolve_gemini_api_key(args.api_key, base_dir=base_dir, script_dir=script_dir)
    if not api_key:
        print(
            "Error: Missing Google Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your environment/.env or pass --api-key YOUR_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        generate_multi_clip_series(
            raw_data,
            base_dir=base_dir,
            default_series_name=default_series_name,
            api_key=api_key,
            base_url=args.base_url,
            series_name_override=args.series_name,
            model_id=args.model_id,
            aspect_ratio=args.aspect_ratio,
            resolution=args.resolution,
            durations=args.durations,
            chain_last_frame=args.chain_last_frame,
            initial_image=args.initial_image,
            final_image=args.final_image,
            start_images=args.start_images,
            end_images=args.end_images,
            output_dir=args.output_dir,
            concurrency=args.concurrency,
            stitch=args.stitch,
            poll_interval_seconds=args.poll_interval,
            max_wait_seconds=args.max_wait,
            ca_bundle=args.ca_bundle,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
