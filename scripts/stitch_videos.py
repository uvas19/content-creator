#!/usr/bin/env python3
"""Standalone Python 3 script to programmatically stitch multiple video clips together.

Stitches any folder of clips (such as `output/video_series/<series_name>/` from
`generate_video_series.py`), an `ffmpeg` `concat_list.txt`, an explicit list of video files,
or a JSON stitch project file into a finished MP4 in `<base_dir>/output/stitched/` alongside
a `.manifest.json` summary.

Features:
  - **Lossless stream copy** (`--mode copy` or automatic `--mode auto` when no transitions or
    canvas resize are needed and codecs/resolutions match) for instant zero-generation-loss joins.
  - **Normalized re-encoding & visual transitions** (`--crossfade 0.5 --transition fade`) using
    `ffmpeg` `xfade` with automatic aspect-preserving letterbox/pillarbox scaling, SAR=1,
    constant framerate, and `AVTB` timebase alignment.
  - **Multi-track audio mixing**: optionally keep/crossfade original clip audio, layer an
    ElevenLabs voiceover (`--voiceover`), and mix background music (`--music` with volume ducking,
    seamless looping, and smooth end fade-out).
  - **Zero external Python dependencies** (Python 3 standard library only; invokes `ffmpeg`
    and `ffprobe` on `PATH`).

Usage Examples:
  1. Stitch a `generate_video_series.py` output folder (lossless auto-mode):
       python3 scripts/stitch_videos.py scripts/output/video_series/studio_day_to_night_video_series

  2. Stitch clips with 0.5s crossfades + ElevenLabs background music + voiceover:
       python3 scripts/stitch_videos.py scripts/output/video_series/studio_day_to_night_video_series \
         --crossfade 0.5 \
         --transition fade \
         --music scripts/output/music/sample_composition_plan.mp3 \
         --music-volume 0.2 \
         --voiceover scripts/output/tts/sample_tts_request.mp3

  3. Stitch explicit video files directly:
       python3 scripts/stitch_videos.py clip_01.mp4 clip_02.mp4 clip_03.mp4 -o final_reel.mp4

  4. Run from a JSON project specification:
       python3 scripts/stitch_videos.py scripts/sample_stitch_project.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
VALID_EXTEND_MODES = {"hold", "loop", "slow", "generate"}
VALID_MODES = {"auto", "copy", "reencode"}
DEFAULT_FPS = 24
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
MIN_CLIP_SPEED = 0.1
MAX_CLIP_SPEED = 10.0
_NONE_TOKENS = {"", "none", "null", "nil", "-"}


class ClipMediaInfo(NamedTuple):
    """Probed metadata for a single input video clip (plus optional playback speed multiplier)."""

    path: Path
    duration: float
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    video_codec: str | None = None
    has_audio: bool = False
    speed: float = 1.0


class StitchPlan(NamedTuple):
    """Resolved execution plan for an ffmpeg stitch job."""

    clips: list[ClipMediaInfo]
    output_path: Path
    manifest_path: Path
    resolved_mode: str
    requested_mode: str
    crossfade_seconds: float
    transition: str
    target_width: int
    target_height: int
    target_fps: int
    total_duration_seconds: float
    keep_clip_audio: bool
    clip_audio_volume: float
    voiceover_path: Path | None
    voiceover_volume: float
    voiceover_delay_seconds: float
    music_path: Path | None
    music_volume: float
    loop_music: bool
    music_fade_out_seconds: float
    crf: int
    preset: str
    smooth_slowmo: bool = False
    video_duration_seconds: float = 0.0
    extend_to_audio: bool = True
    music_start_seconds: float = 0.0
    music_duration_seconds: float | None = None
    extend_mode: str = "hold"


def effective_clip_duration(clip: ClipMediaInfo) -> float:
    """Return a clip's post-speed playback duration in seconds (`duration / speed`)."""
    spd = clip.speed if clip.speed > 0 else 1.0
    return clip.duration / spd


def parse_speed_value(raw: Any, *, label: str = "speed") -> float:
    """Parse a speed multiplier like `1.5`, `'1.5x'`, or `'0.5'` and validate `[0.1, 10.0]`."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
    elif isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned.endswith("x"):
            cleaned = cleaned[:-1].strip()
        try:
            val = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid {label} '{raw}'. Expected a positive number like 0.5 or 1.5.") from exc
    else:
        raise ValueError(f"Invalid {label} '{raw!r}'. Expected a positive number.")

    if not (MIN_CLIP_SPEED <= val <= MAX_CLIP_SPEED):
        raise ValueError(
            f"{label} ({val}) must be between {MIN_CLIP_SPEED}x and {MAX_CLIP_SPEED}x."
        )
    return round(val, 6)


def resolve_per_clip_speeds(
    *,
    count: int,
    per_item_raw_speeds: list[Any] | None = None,
    config_default_speed: Any = None,
    config_speeds: Any = None,
    cli_default_speed: float | None = None,
    cli_speeds: list[str] | None = None,
) -> list[float]:
    """Resolve `count` per-clip speed multipliers with priority: CLI `--speeds` > CLI `--speed` > per-clip JSON > JSON `clip_speeds` > JSON `speed` > 1.0."""
    base_speed = 1.0
    if config_default_speed is not None:
        base_speed = parse_speed_value(config_default_speed, label="default speed")
    if cli_default_speed is not None:
        base_speed = parse_speed_value(cli_default_speed, label="--speed")

    speeds = [base_speed] * count

    def _apply_speed_spec(spec: Any, source_label: str) -> None:
        if spec is None:
            return
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            v = parse_speed_value(spec, label=source_label)
            for i in range(count):
                speeds[i] = v
            return
        if isinstance(spec, dict):
            for k_raw, v_raw in spec.items():
                try:
                    idx_1 = int(str(k_raw).strip())
                except ValueError as exc:
                    raise ValueError(f"{source_label} key '{k_raw}' must be a 1-based clip index.") from exc
                if not (1 <= idx_1 <= count):
                    raise ValueError(
                        f"{source_label} clip index {idx_1} is out of range (1..{count})."
                    )
                speeds[idx_1 - 1] = parse_speed_value(v_raw, label=f"{source_label}[{idx_1}]")
            return
        if isinstance(spec, list):
            if not spec:
                return
            str_items = [str(x).strip() for x in spec]
            is_sparse = all("=" in s for s in str_items)
            if is_sparse:
                for entry in str_items:
                    idx_part, _, val_part = entry.partition("=")
                    try:
                        idx_1 = int(idx_part.strip())
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid sparse entry '{entry}' in {source_label}; expected INDEX=SPEED (e.g. '2=0.5')."
                        ) from exc
                    if not (1 <= idx_1 <= count):
                        raise ValueError(
                            f"{source_label} clip index {idx_1} is out of range (1..{count})."
                        )
                    speeds[idx_1 - 1] = parse_speed_value(
                        val_part, label=f"{source_label}[{idx_1}]"
                    )
                return
            if any("=" in s for s in str_items):
                raise ValueError(
                    f"Do not mix positional values and 'INDEX=SPEED' overrides in {source_label}."
                )
            if len(spec) == 1:
                v = parse_speed_value(spec[0], label=source_label)
                for i in range(count):
                    speeds[i] = v
                return
            if len(spec) != count:
                raise ValueError(
                    f"{source_label} has {len(spec)} entries, expected 1, {count}, or sparse 'INDEX=SPEED' overrides."
                )
            for i, item in enumerate(spec):
                speeds[i] = parse_speed_value(item, label=f"{source_label}[{i + 1}]")
            return
        raise ValueError(f"Unsupported {source_label} format: {spec!r}")

    _apply_speed_spec(config_speeds, "clip_speeds")

    if per_item_raw_speeds is not None:
        for i, raw_s in enumerate(per_item_raw_speeds):
            if raw_s is not None and cli_default_speed is None:
                speeds[i] = parse_speed_value(raw_s, label=f"clips[{i + 1}].speed")

    _apply_speed_spec(cli_speeds, "--speeds")
    return speeds


def build_atempo_filter_chain(speed: float) -> str:
    """Build a pitch-preserving `ffmpeg` `atempo` chain for `speed` (chaining stages when `< 0.5`)."""
    if abs(speed - 1.0) <= 1e-6:
        return ""
    remaining = speed
    stages: list[str] = []
    while remaining < 0.5 - 1e-9:
        stages.append("atempo=0.5000")
        remaining /= 0.5
    while remaining > 100.0 + 1e-9:
        stages.append("atempo=100.0000")
        remaining /= 100.0
    stages.append(f"atempo={remaining:.4f}")
    return ",".join(stages)


def _slugify_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or "stitched_video"


def _normalize_optional_str(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text.lower() in _NONE_TOKENS:
        return None
    return text


def _parse_frame_rate(raw_rate: str | None) -> float | None:
    if not raw_rate:
        return None
    text = raw_rate.strip()
    if "/" in text:
        num_s, _, den_s = text.partition("/")
        try:
            num = float(num_s)
            den = float(den_s)
            if den > 0 and num > 0:
                return round(num / den, 4)
        except ValueError:
            return None
        return None
    try:
        val = float(text)
        return val if val > 0 else None
    except ValueError:
        return None


def _ensure_even(dim: int) -> int:
    """Ensure H.264 yuv420p dimensions are positive even integers."""
    val = max(2, int(dim))
    return val if val % 2 == 0 else val + 1


def _infer_base_dir_from_media_path(target: Path) -> Path:
    """Infer `<base_dir>` so `<base_dir>/output/video_series/<name>` maps back to `<base_dir>`."""
    resolved = target.resolve()
    directory = resolved if resolved.is_dir() else resolved.parent
    # Handle <base_dir>/output/<category>/<series_name>
    if directory.parent.parent.name == "output":
        return directory.parent.parent.parent
    # Handle <base_dir>/output/<category>
    if directory.parent.name == "output":
        return directory.parent.parent
    return directory.parent


def _resolve_clips_directory(raw_dir: str | Path, search_roots: list[Path]) -> Path:
    cand = Path(raw_dir).expanduser()
    if cand.is_absolute():
        if cand.is_dir():
            return cand.resolve()
        raise FileNotFoundError(f"Clips directory not found: {cand}")

    checked: list[Path] = []
    for root in search_roots:
        for option in (
            (root / cand).resolve(),
            (root / "output" / "video_series" / cand).resolve(),
            (root / "output" / "video" / cand).resolve(),
        ):
            if option not in checked:
                checked.append(option)
            if option.is_dir():
                return option

    direct = cand.resolve()
    if direct.is_dir():
        return direct
    raise FileNotFoundError(
        f"Clips directory '{raw_dir}' not found (searched: {', '.join(str(p) for p in checked[:4])})"
    )


def _resolve_media_file(
    raw_path: str | Path,
    search_roots: list[Path],
    category_subdirs: tuple[str, ...],
    label: str,
) -> Path:
    cand = Path(raw_path).expanduser()
    if cand.is_absolute():
        if cand.is_file():
            return cand.resolve()
        raise FileNotFoundError(f"{label} file not found: {cand}")

    checked: list[Path] = []
    for root in search_roots:
        candidates = [(root / cand).resolve()]
        for sub in category_subdirs:
            candidates.append((root / "output" / sub / cand).resolve())
        for opt in candidates:
            if opt not in checked:
                checked.append(opt)
            if opt.is_file():
                return opt

    direct = cand.resolve()
    if direct.is_file():
        return direct
    raise FileNotFoundError(
        f"{label} file '{raw_path}' not found (searched: {', '.join(str(p) for p in checked[:5])})"
    )


def parse_concat_list_file(concat_file: Path) -> list[Path]:
    """Parse an ffmpeg `concat_list.txt` file into ordered resolved clip paths."""
    resolved_concat = concat_file.expanduser().resolve()
    if not resolved_concat.is_file():
        raise FileNotFoundError(f"Concat list file not found: {resolved_concat}")

    parent = resolved_concat.parent
    clips: list[Path] = []
    for raw_line in resolved_concat.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("file "):
            token = line[len("file ") :].strip()
            if (token.startswith("'") and token.endswith("'")) or (
                token.startswith('"') and token.endswith('"')
            ):
                token = token[1:-1].replace("'\\''", "'")
            clip_path = Path(token).expanduser()
            if not clip_path.is_absolute():
                clip_path = (parent / clip_path).resolve()
            else:
                clip_path = clip_path.resolve()
            if not clip_path.is_file():
                raise FileNotFoundError(
                    f"Clip referenced in {resolved_concat} does not exist: {clip_path}"
                )
            clips.append(clip_path)
    if len(clips) < 2:
        raise ValueError(f"Expected at least 2 clips in {resolved_concat}, found {len(clips)}.")
    return clips


def discover_clips_in_directory(clips_dir: Path) -> list[Path]:
    """Discover ordered video clips in a directory.

    Priority:
      1. `manifest.json` (`clips[*].filename` or `clips[*].output_video`)
      2. `concat_list.txt` (`file '...'` entries)
      3. Sorted video files (`*.mp4`, `*.mov`, `*.m4v`, `*.webm`, `*.mkv`), excluding
         previously stitched outputs (`*_stitched.*`).
    """
    resolved_dir = clips_dir.expanduser().resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Clips directory not found: {resolved_dir}")

    manifest_path = resolved_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw_clips = manifest.get("clips")
            if isinstance(raw_clips, list) and raw_clips:
                discovered: list[Path] = []
                for entry in raw_clips:
                    if not isinstance(entry, dict):
                        continue
                    fname = entry.get("filename")
                    out_vid = entry.get("output_video")
                    candidate: Path | None = None
                    if isinstance(fname, str) and fname.strip():
                        p = (resolved_dir / fname.strip()).resolve()
                        if p.is_file():
                            candidate = p
                    if candidate is None and isinstance(out_vid, str) and out_vid.strip():
                        p = Path(out_vid.strip()).expanduser()
                        if not p.is_absolute():
                            p = (resolved_dir / p).resolve()
                        if p.is_file():
                            candidate = p.resolve()
                    if candidate is not None:
                        discovered.append(candidate)
                if len(discovered) >= 2:
                    return discovered
        except (OSError, json.JSONDecodeError):
            pass

    concat_path = resolved_dir / "concat_list.txt"
    if concat_path.is_file():
        return parse_concat_list_file(concat_path)

    files = sorted(
        p.resolve()
        for p in resolved_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTENSIONS
        and not p.stem.endswith("_stitched")
    )
    if len(files) < 2:
        raise ValueError(
            f"Expected at least 2 video clips in {resolved_dir}, found {len(files)}."
        )
    return files


def probe_clip(
    clip_path: Path,
    *,
    ffprobe_bin: str | None,
    dry_run: bool = False,
    fallback_duration: float = 5.0,
) -> ClipMediaInfo:
    """Inspect a video clip's duration, resolution, framerate, video codec, and audio presence."""
    resolved = clip_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Video clip not found: {resolved}")

    if ffprobe_bin is None:
        if dry_run:
            return ClipMediaInfo(
                path=resolved,
                duration=fallback_duration,
                width=DEFAULT_WIDTH,
                height=DEFAULT_HEIGHT,
                fps=float(DEFAULT_FPS),
                video_codec="h264",
                has_audio=False,
            )
        raise RuntimeError(
            "Required tool 'ffprobe' (installed with ffmpeg) was not found on PATH. "
            "Install ffmpeg first (e.g. 'brew install ffmpeg' on macOS or 'sudo apt-get install ffmpeg' on Ubuntu)."
        )

    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,duration",
            "-of",
            "json",
            str(resolved),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if dry_run:
            return ClipMediaInfo(
                path=resolved,
                duration=fallback_duration,
                width=DEFAULT_WIDTH,
                height=DEFAULT_HEIGHT,
                fps=float(DEFAULT_FPS),
                video_codec="h264",
                has_audio=False,
            )
        err_msg = proc.stderr.strip() or f"ffprobe exited with status {proc.returncode}"
        raise RuntimeError(f"Failed to probe video clip {resolved}: {err_msg}")

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    video_codec: str | None = None
    has_audio = False
    stream_durations: list[float] = []

    for stream in streams:
        if not isinstance(stream, dict):
            continue
        stype = stream.get("codec_type")
        s_dur = stream.get("duration")
        if s_dur is not None:
            try:
                val = float(s_dur)
                if val > 0:
                    stream_durations.append(val)
            except (TypeError, ValueError):
                pass
        if stype == "video" and video_codec is None:
            video_codec = stream.get("codec_name")
            if isinstance(stream.get("width"), int):
                width = int(stream["width"])
            if isinstance(stream.get("height"), int):
                height = int(stream["height"])
            fps = _parse_frame_rate(stream.get("r_frame_rate"))
        elif stype == "audio":
            has_audio = True

    duration: float | None = None
    if fmt.get("duration") is not None:
        try:
            d_val = float(fmt["duration"])
            if d_val > 0:
                duration = d_val
        except (TypeError, ValueError):
            duration = None

    if duration is None and stream_durations:
        duration = max(stream_durations)

    if duration is None or duration <= 0:
        if dry_run:
            duration = fallback_duration
        else:
            raise RuntimeError(f"Could not determine positive duration for clip: {resolved}")

    return ClipMediaInfo(
        path=resolved,
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        video_codec=video_codec,
        has_audio=has_audio,
    )


def probe_audio_duration(audio_path: Path, *, ffprobe_bin: str | None) -> float | None:
    """Return an audio file's duration in seconds via ffprobe, or `None` if it cannot be determined."""
    if ffprobe_bin is not None:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                val = float((proc.stdout or "").strip().splitlines()[0])
                if val > 0:
                    return val
            except (ValueError, IndexError):
                pass

    # Fallback: fully decode with ffmpeg (exact even when container headers lack a duration, e.g. raw VBR mp3)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return None
    proc = subprocess.run(
        [ffmpeg_bin, "-v", "info", "-i", str(audio_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    times = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if not times:
        return None
    h, m, sec = times[-1]
    val = int(h) * 3600 + int(m) * 60 + float(sec)
    return val if val > 0 else None


def _can_stream_copy_video(
    clips: list[ClipMediaInfo],
    *,
    crossfade_seconds: float,
    explicit_width: int | None,
    explicit_height: int | None,
    explicit_fps: int | None,
) -> bool:
    if crossfade_seconds > 0:
        return False
    if any(abs(c.speed - 1.0) > 1e-6 for c in clips):
        return False
    if explicit_width is not None or explicit_height is not None or explicit_fps is not None:
        return False

    first = clips[0]
    if not first.video_codec or not first.width or not first.height:
        return False

    for clip in clips[1:]:
        if (
            clip.video_codec != first.video_codec
            or clip.width != first.width
            or clip.height != first.height
        ):
            return False
    return True


def compute_stitched_duration(durations: list[float], crossfade_seconds: float) -> float:
    """Compute exact output video duration accounting for pairwise xfade overlaps."""
    if not durations:
        return 0.0
    if crossfade_seconds <= 0:
        return round(sum(durations), 4)
    acc = durations[0]
    for dur in durations[1:]:
        acc = acc + dur - crossfade_seconds
    return round(max(0.01, acc), 4)


def _format_concat_entry(clip_path: Path) -> str:
    escaped = str(clip_path).replace("'", "'\\''")
    return f"file '{escaped}'"


def build_ffmpeg_command(
    plan: StitchPlan,
    *,
    ffmpeg_bin: str,
    concat_list_path: Path | None,
) -> list[str]:
    """Construct the exact `ffmpeg` argv for `plan`."""
    total_dur = plan.total_duration_seconds
    any_clip_has_audio = any(c.has_audio for c in plan.clips)
    all_clips_have_audio = all(c.has_audio for c in plan.clips)
    include_clip_audio = plan.keep_clip_audio and any_clip_has_audio
    has_external_audio = plan.voiceover_path is not None or plan.music_path is not None

    # Fast path: lossless video stream copy via concat demuxer
    if plan.resolved_mode == "copy":
        if concat_list_path is None:
            raise ValueError("concat_list_path is required when resolved_mode == 'copy'.")

        # Pure stream copy when no external audio is mixed and clip audio doesn't need synthesis/filtering
        if (
            not has_external_audio
            and (not include_clip_audio or (all_clips_have_audio and plan.clip_audio_volume == 1.0))
        ):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c:v",
                "copy",
            ]
            if include_clip_audio:
                cmd.extend(["-c:a", "copy"])
            else:
                cmd.append("-an")
            cmd.extend(["-movflags", "+faststart", str(plan.output_path)])
            return cmd

        # Hybrid lossless video copy + multi-track audio filter_complex (voiceover / music / volume)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
        ]
        next_input_idx = 1
        vo_idx: int | None = None
        music_idx: int | None = None

        if plan.voiceover_path is not None:
            vo_idx = next_input_idx
            cmd.extend(["-i", str(plan.voiceover_path)])
            next_input_idx += 1

        if plan.music_path is not None:
            music_idx = next_input_idx
            if plan.loop_music:
                cmd.extend(["-stream_loop", "-1"])
            cmd.extend(["-i", str(plan.music_path)])
            next_input_idx += 1

        filter_parts: list[str] = []
        audio_tracks: list[str] = []

        if include_clip_audio and all_clips_have_audio:
            filter_parts.append(
                f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                f"volume={plan.clip_audio_volume:.4f},"
                f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS[atrk_clip]"
            )
            audio_tracks.append("[atrk_clip]")

        _append_external_audio_filters(
            plan=plan,
            vo_idx=vo_idx,
            music_idx=music_idx,
            filter_parts=filter_parts,
            audio_tracks=audio_tracks,
        )

        final_audio_label = _finalize_audio_mix(
            filter_parts=filter_parts,
            audio_tracks=audio_tracks,
        )

        cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "0:v:0", "-c:v", "copy"])
        if final_audio_label is not None:
            cmd.extend(["-map", final_audio_label, "-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", str(plan.output_path)])
        return cmd

    # Re-encode mode (supports crossfades, mixed resolutions/codecs/framerates, & mixed silent/audio clips)
    cmd = [ffmpeg_bin, "-y"]
    for clip in plan.clips:
        cmd.extend(["-i", str(clip.path)])

    next_input_idx = len(plan.clips)
    vo_idx = None
    music_idx = None

    if plan.voiceover_path is not None:
        vo_idx = next_input_idx
        cmd.extend(["-i", str(plan.voiceover_path)])
        next_input_idx += 1

    if plan.music_path is not None:
        music_idx = next_input_idx
        if plan.loop_music:
            cmd.extend(["-stream_loop", "-1"])
        cmd.extend(["-i", str(plan.music_path)])
        next_input_idx += 1

    filter_parts = []
    w = plan.target_width
    h = plan.target_height
    fps = plan.target_fps
    n = len(plan.clips)

    # 1. Re-time (if speed != 1.0) and normalize each video stream to uniform canvas, SAR, framerate, pixel format, and timebase
    for idx, clip in enumerate(plan.clips):
        has_speed_change = abs(clip.speed - 1.0) > 1e-6
        pts_clause = f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}," if has_speed_change else ""
        if plan.smooth_slowmo and clip.speed < 0.999:
            rate_clause = f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir"
        else:
            rate_clause = f"fps={fps}"
        filter_parts.append(
            f"[{idx}:v]{pts_clause}scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,{rate_clause},"
            f"format=yuv420p,settb=AVTB[v{idx}]"
        )

    # 2. Stitch video streams via pairwise xfade or hard-cut concat
    cf = plan.crossfade_seconds
    if cf > 0:
        prev_label = "[v0]"
        accumulated = effective_clip_duration(plan.clips[0])
        for idx in range(1, n):
            offset = max(0.0, accumulated - cf)
            out_label = "[vout]" if idx == n - 1 else f"[vx{idx}]"
            filter_parts.append(
                f"{prev_label}[v{idx}]xfade=transition={plan.transition}:"
                f"duration={cf:.4f}:offset={offset:.4f}{out_label}"
            )
            accumulated = accumulated + effective_clip_duration(plan.clips[idx]) - cf
            prev_label = out_label
        video_out_label = prev_label
    else:
        v_inputs = "".join(f"[v{idx}]" for idx in range(n))
        filter_parts.append(f"{v_inputs}concat=n={n}:v=1:a=0[vout]")
        video_out_label = "[vout]"

    # 2b. Extend the video (freeze last frame) when audio tracks outlast the stitched clips
    pad_seconds = plan.total_duration_seconds - plan.video_duration_seconds
    if plan.video_duration_seconds > 0 and pad_seconds > 0.02:
        if plan.extend_mode == "loop":
            loop_frames = int(math.ceil(plan.video_duration_seconds * fps)) + 2
            filter_parts.append(
                f"{video_out_label}loop=loop=-1:size={loop_frames}:start=0,"
                f"trim=duration={plan.total_duration_seconds:.4f},setpts=PTS-STARTPTS[vext]"
            )
        else:
            filter_parts.append(
                f"{video_out_label}tpad=stop_mode=clone:stop_duration={pad_seconds:.4f}[vext]"
            )
        video_out_label = "[vext]"

    # 3. Build optional clip audio + voiceover + background music mix
    audio_tracks = []
    if include_clip_audio:
        for idx, clip in enumerate(plan.clips):
            eff_dur = effective_clip_duration(clip)
            if clip.has_audio:
                atempo_chain = build_atempo_filter_chain(clip.speed)
                atempo_prefix = f"{atempo_chain}," if atempo_chain else ""
                filter_parts.append(
                    f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                    f"{atempo_prefix}atrim=0:{eff_dur:.4f},asetpts=PTS-STARTPTS[ac{idx}]"
                )
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100:d={eff_dur:.4f},"
                    f"asetpts=PTS-STARTPTS[ac{idx}]"
                )

        if cf > 0:
            prev_a = "[ac0]"
            for idx in range(1, n):
                out_a = "[aclip_joined]" if idx == n - 1 else f"[acx{idx}]"
                filter_parts.append(
                    f"{prev_a}[ac{idx}]acrossfade=d={cf:.4f}:c1=tri:c2=tri{out_a}"
                )
                prev_a = out_a
            joined_clip_audio = prev_a
        else:
            a_inputs = "".join(f"[ac{idx}]" for idx in range(n))
            filter_parts.append(f"{a_inputs}concat=n={n}:v=0:a=1[aclip_joined]")
            joined_clip_audio = "[aclip_joined]"

        filter_parts.append(
            f"{joined_clip_audio}volume={plan.clip_audio_volume:.4f},"
            f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS[atrk_clip]"
        )
        audio_tracks.append("[atrk_clip]")

    _append_external_audio_filters(
        plan=plan,
        vo_idx=vo_idx,
        music_idx=music_idx,
        filter_parts=filter_parts,
        audio_tracks=audio_tracks,
    )

    final_audio_label = _finalize_audio_mix(
        filter_parts=filter_parts,
        audio_tracks=audio_tracks,
    )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            video_out_label,
            "-c:v",
            "libx264",
            "-preset",
            plan.preset,
            "-crf",
            str(plan.crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if final_audio_label is not None:
        cmd.extend(["-map", final_audio_label, "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(plan.output_path)])
    return cmd


def _append_external_audio_filters(
    *,
    plan: StitchPlan,
    vo_idx: int | None,
    music_idx: int | None,
    filter_parts: list[str],
    audio_tracks: list[str],
) -> None:
    total_dur = plan.total_duration_seconds

    if vo_idx is not None:
        delay_ms = max(0, int(round(plan.voiceover_delay_seconds * 1000.0)))
        delay_clause = f"adelay={delay_ms}:all=1," if delay_ms > 0 else ""
        filter_parts.append(
            f"[{vo_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume={plan.voiceover_volume:.4f},{delay_clause}"
            f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f},asetpts=PTS-STARTPTS[atrk_vo]"
        )
        audio_tracks.append("[atrk_vo]")

    if music_idx is not None:
        start = max(0.0, plan.music_start_seconds)
        available = max(0.05, total_dur - start)
        window = (
            min(plan.music_duration_seconds, available)
            if plan.music_duration_seconds is not None
            else available
        )
        fade_clause = ""
        if plan.music_fade_out_seconds > 0 and window > 0.05:
            fade_d = min(plan.music_fade_out_seconds, window)
            fade_st = max(0.0, window - fade_d)
            fade_clause = f",afade=t=out:st={fade_st:.4f}:d={fade_d:.4f}"
        delay_ms = int(round(start * 1000.0))
        delay_clause = f",adelay={delay_ms}:all=1" if delay_ms > 0 else ""
        filter_parts.append(
            f"[{music_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume={plan.music_volume:.4f},"
            f"apad=whole_dur={window:.4f},atrim=0:{window:.4f},asetpts=PTS-STARTPTS"
            f"{fade_clause}{delay_clause},"
            f"apad=whole_dur={total_dur:.4f},atrim=0:{total_dur:.4f}[atrk_music]"
        )
        audio_tracks.append("[atrk_music]")


def _finalize_audio_mix(
    *,
    filter_parts: list[str],
    audio_tracks: list[str],
) -> str | None:
    if not audio_tracks:
        return None
    if len(audio_tracks) == 1:
        return audio_tracks[0]
    joined = "".join(audio_tracks)
    filter_parts.append(
        f"{joined}amix=inputs={len(audio_tracks)}:duration=first:dropout_transition=0:normalize=0[aout]"
    )
    return "[aout]"


def prepare_stitch_plan(
    raw_config: dict[str, Any],
    *,
    base_dir: Path,
    script_dir: Path,
    default_output_name: str,
    explicit_clip_paths: list[Path] | None = None,
    clips_dir_override: Path | None = None,
    output_override: Path | None = None,
    output_dir_override: Path | None = None,
    output_name_override: str | None = None,
    mode_override: str | None = None,
    crossfade_override: float | None = None,
    transition_override: str | None = None,
    width_override: int | None = None,
    height_override: int | None = None,
    fps_override: int | None = None,
    keep_clip_audio_override: bool | None = None,
    clip_audio_volume_override: float | None = None,
    voiceover_override: str | None = None,
    voiceover_volume_override: float | None = None,
    voiceover_delay_override: float | None = None,
    music_override: str | None = None,
    music_volume_override: float | None = None,
    loop_music_override: bool | None = None,
    music_fade_out_override: float | None = None,
    crf_override: int | None = None,
    preset_override: str | None = None,
    speed_override: float | None = None,
    speeds_override: list[str] | None = None,
    smooth_slowmo_override: bool | None = None,
    music_start_override: float | None = None,
    music_duration_override: float | None = None,
    extend_to_audio_override: bool | None = None,
    extend_mode_override: str | None = None,
    dry_run: bool = False,
    min_clips: int = 2,
) -> StitchPlan:
    """Resolve input clips, audio tracks, canvas settings, and output paths into a `StitchPlan`."""
    cwd = Path.cwd().resolve()
    search_roots: list[Path] = []
    for candidate_root in (base_dir.resolve(), script_dir.resolve(), cwd):
        if candidate_root not in search_roots:
            search_roots.append(candidate_root)

    # 1. Resolve ordered input clips (and optional per-clip JSON speed fields)
    clip_paths: list[Path] = []
    per_item_raw_speeds: list[Any] | None = None
    inferred_name = default_output_name

    if explicit_clip_paths:
        for p in explicit_clip_paths:
            clip_paths.append(
                _resolve_media_file(
                    p,
                    search_roots=search_roots,
                    category_subdirs=("video_series", "video"),
                    label="Video clip",
                )
            )
    elif clips_dir_override is not None:
        resolved_dir = _resolve_clips_directory(clips_dir_override, search_roots=search_roots)
        clip_paths = discover_clips_in_directory(resolved_dir)
        inferred_name = resolved_dir.name
    elif isinstance(raw_config.get("clips"), list) and raw_config["clips"]:
        per_item_raw_speeds = []
        for item in raw_config["clips"]:
            if isinstance(item, dict):
                raw_clip_val = item.get("path") or item.get("video_path") or item.get("file")
                per_item_raw_speeds.append(
                    item.get("speed") if item.get("speed") is not None else item.get("playback_rate")
                )
            else:
                raw_clip_val = item
                per_item_raw_speeds.append(None)
            if not raw_clip_val:
                raise ValueError("Each entry in 'clips' must specify a file path.")
            clip_paths.append(
                _resolve_media_file(
                    str(raw_clip_val),
                    search_roots=search_roots,
                    category_subdirs=("video_series", "video"),
                    label="Video clip",
                )
            )
    elif _normalize_optional_str(raw_config.get("concat_list")) is not None:
        concat_file = _resolve_media_file(
            str(raw_config["concat_list"]),
            search_roots=search_roots,
            category_subdirs=("video_series", "video"),
            label="Concat list",
        )
        clip_paths = parse_concat_list_file(concat_file)
        inferred_name = concat_file.parent.name
    elif _normalize_optional_str(raw_config.get("clips_dir")) is not None:
        resolved_dir = _resolve_clips_directory(
            str(raw_config["clips_dir"]),
            search_roots=search_roots,
        )
        clip_paths = discover_clips_in_directory(resolved_dir)
        inferred_name = resolved_dir.name
    else:
        raise ValueError(
            "No video clips specified. Pass 2+ clip paths, a clips folder / concat_list.txt, "
            "--clips-dir, or a JSON config containing 'clips_dir' or 'clips'."
        )

    if len(clip_paths) < min_clips:
        raise ValueError(
            f"At least {min_clips} video clip(s) are required to stitch (got {len(clip_paths)})."
        )

    # 2. Resolve per-clip playback speeds and probe clips via ffprobe
    resolved_speeds = resolve_per_clip_speeds(
        count=len(clip_paths),
        per_item_raw_speeds=per_item_raw_speeds,
        config_default_speed=(
            raw_config.get("speed")
            if raw_config.get("speed") is not None
            else raw_config.get("default_speed")
        ),
        config_speeds=(
            raw_config.get("clip_speeds")
            if raw_config.get("clip_speeds") is not None
            else raw_config.get("speeds")
        ),
        cli_default_speed=speed_override,
        cli_speeds=speeds_override,
    )

    ffprobe_bin = shutil.which("ffprobe")
    probed_clips = [
        probe_clip(p, ffprobe_bin=ffprobe_bin, dry_run=dry_run)._replace(speed=spd)
        for p, spd in zip(clip_paths, resolved_speeds)
    ]

    smooth_slowmo = (
        smooth_slowmo_override
        if smooth_slowmo_override is not None
        else bool(raw_config.get("smooth_slowmo", False))
    )

    # 3. Resolve stitch parameters (CLI overrides > JSON config > defaults)
    requested_mode = (
        mode_override
        or _normalize_optional_str(raw_config.get("mode"))
        or "auto"
    ).lower()
    if requested_mode not in VALID_MODES:
        raise ValueError(f"Invalid mode '{requested_mode}'. Choose from: {sorted(VALID_MODES)}.")

    raw_cf = (
        crossfade_override
        if crossfade_override is not None
        else raw_config.get("crossfade_seconds", raw_config.get("crossfade", 0.0))
    )
    crossfade_seconds = float(raw_cf or 0.0)
    if crossfade_seconds < 0:
        raise ValueError("crossfade_seconds must be >= 0.")
    if len(probed_clips) < 2:
        crossfade_seconds = 0.0

    if crossfade_seconds > 0:
        shortest_clip = min(effective_clip_duration(c) for c in probed_clips)
        if crossfade_seconds >= shortest_clip:
            raise ValueError(
                f"crossfade_seconds ({crossfade_seconds:.2f}s) must be smaller than the shortest "
                f"post-speed clip duration ({shortest_clip:.2f}s)."
            )

    transition = (
        transition_override
        or _normalize_optional_str(raw_config.get("transition"))
        or "fade"
    )

    cfg_width = raw_config.get("width")
    cfg_height = raw_config.get("height")
    cfg_fps = raw_config.get("fps")

    explicit_width = width_override if width_override is not None else (int(cfg_width) if cfg_width else None)
    explicit_height = height_override if height_override is not None else (int(cfg_height) if cfg_height else None)
    explicit_fps = fps_override if fps_override is not None else (int(cfg_fps) if cfg_fps else None)

    first_clip = probed_clips[0]
    target_width = _ensure_even(explicit_width or first_clip.width or DEFAULT_WIDTH)
    target_height = _ensure_even(explicit_height or first_clip.height or DEFAULT_HEIGHT)
    target_fps = max(1, int(round(explicit_fps or first_clip.fps or DEFAULT_FPS)))

    keep_clip_audio = (
        keep_clip_audio_override
        if keep_clip_audio_override is not None
        else bool(raw_config.get("keep_clip_audio", True))
    )
    clip_audio_volume = float(
        clip_audio_volume_override
        if clip_audio_volume_override is not None
        else raw_config.get("clip_audio_volume", 1.0)
    )

    # Resolve optional voiceover & music files
    raw_vo = (
        voiceover_override
        if voiceover_override is not None
        else (raw_config.get("voiceover_path") or raw_config.get("voiceover"))
    )
    vo_str = _normalize_optional_str(raw_vo)
    voiceover_path = (
        _resolve_media_file(
            vo_str,
            search_roots=search_roots,
            category_subdirs=("tts", "audio"),
            label="Voiceover audio",
        )
        if vo_str is not None
        else None
    )
    voiceover_volume = float(
        voiceover_volume_override
        if voiceover_volume_override is not None
        else raw_config.get("voiceover_volume", 1.0)
    )
    voiceover_delay_seconds = float(
        voiceover_delay_override
        if voiceover_delay_override is not None
        else raw_config.get("voiceover_delay_seconds", raw_config.get("voiceover_delay", 0.0))
    )

    raw_music = (
        music_override
        if music_override is not None
        else (raw_config.get("music_path") or raw_config.get("music"))
    )
    music_str = _normalize_optional_str(raw_music)
    music_path = (
        _resolve_media_file(
            music_str,
            search_roots=search_roots,
            category_subdirs=("music", "audio"),
            label="Background music",
        )
        if music_str is not None
        else None
    )
    music_volume = float(
        music_volume_override
        if music_volume_override is not None
        else raw_config.get("music_volume", 0.2)
    )
    loop_music = (
        loop_music_override
        if loop_music_override is not None
        else bool(raw_config.get("loop_music", True))
    )
    music_fade_out_seconds = float(
        music_fade_out_override
        if music_fade_out_override is not None
        else raw_config.get("music_fade_out_seconds", raw_config.get("music_fade_out", 1.5))
    )

    crf = int(crf_override if crf_override is not None else raw_config.get("crf", 18))
    preset = str(preset_override or raw_config.get("preset") or "medium")

    # 3b. Music window + extend-to-audio resolution
    def _cfg_float(override: float | None, *keys: str) -> float | None:
        if override is not None:
            return float(override)
        for key in keys:
            if raw_config.get(key) is not None:
                return float(raw_config[key])
        return None

    music_start_seconds = _cfg_float(
        music_start_override, "music_start_seconds", "music_delay_seconds", "music_start"
    ) or 0.0
    music_duration_seconds = _cfg_float(
        music_duration_override, "music_duration_seconds", "music_duration"
    )
    if music_start_seconds < 0:
        raise ValueError("music_start_seconds must be >= 0.")
    if music_duration_seconds is not None and music_duration_seconds <= 0:
        raise ValueError("music_duration_seconds must be > 0.")
    extend_to_audio = (
        extend_to_audio_override
        if extend_to_audio_override is not None
        else bool(raw_config.get("extend_to_audio", True))
    )

    video_duration = compute_stitched_duration(
        [effective_clip_duration(c) for c in probed_clips],
        crossfade_seconds=crossfade_seconds,
    )
    total_duration = video_duration
    if extend_to_audio:
        if voiceover_path is not None:
            vo_len = probe_audio_duration(voiceover_path, ffprobe_bin=ffprobe_bin)
            if vo_len is not None:
                total_duration = max(total_duration, voiceover_delay_seconds + vo_len)
        if music_path is not None:
            if music_duration_seconds is not None:
                total_duration = max(total_duration, music_start_seconds + music_duration_seconds)
            elif not loop_music:
                mu_len = probe_audio_duration(music_path, ffprobe_bin=ffprobe_bin)
                if mu_len is not None:
                    total_duration = max(total_duration, music_start_seconds + mu_len)
    total_duration = round(total_duration, 4)
    if music_path is not None and music_start_seconds >= total_duration:
        raise ValueError(
            f"music_start_seconds ({music_start_seconds:.2f}s) must be smaller than the final "
            f"video duration ({total_duration:.2f}s)."
        )
    needs_video_extension = total_duration - video_duration > 0.02

    extend_mode = str(extend_mode_override or raw_config.get("extend_mode") or "hold").strip().lower()
    if extend_mode not in VALID_EXTEND_MODES:
        raise ValueError(f"Invalid extend_mode '{extend_mode}'. Choose from: {sorted(VALID_EXTEND_MODES)}.")
    if extend_mode == "generate":
        # New clips are generated upstream (produce_video.py); any leftover gap is held on the last frame
        extend_mode = "hold"
    if needs_video_extension and extend_mode == "slow":
        # Stretch every clip uniformly (slow motion) so the video lasts exactly as long as the audio
        eff_sum = sum(effective_clip_duration(c) for c in probed_clips)
        overlaps = max(0, len(probed_clips) - 1) * crossfade_seconds
        factor = eff_sum / (total_duration + overlaps)
        new_speeds = [c.speed * factor for c in probed_clips]
        if min(new_speeds) < MIN_CLIP_SPEED:
            raise ValueError(
                f"extend_mode=slow would need a {min(new_speeds):.3f}x playback speed (minimum {MIN_CLIP_SPEED}x); "
                "use extend_mode=loop/hold or add more video clips."
            )
        probed_clips = [c._replace(speed=round(c.speed * factor, 6)) for c in probed_clips]
        video_duration = compute_stitched_duration(
            [effective_clip_duration(c) for c in probed_clips],
            crossfade_seconds=crossfade_seconds,
        )
        needs_video_extension = total_duration - video_duration > 0.02

    # 4. Decide resolved mode ('copy' vs 'reencode')
    any_clip_audio = any(c.has_audio for c in probed_clips)
    all_clip_audio = all(c.has_audio for c in probed_clips)
    mixed_clip_audio_needs_synthesis = keep_clip_audio and any_clip_audio and not all_clip_audio
    any_speed_change = any(abs(c.speed - 1.0) > 1e-6 for c in probed_clips)

    if requested_mode == "copy":
        if crossfade_seconds > 0:
            raise ValueError(
                "Cannot use --mode copy with --crossfade > 0 (visual crossfades require frame re-encoding; "
                "use --mode auto or --mode reencode)."
            )
        if any_speed_change:
            raise ValueError(
                "Cannot use --mode copy when clip speed != 1.0 (speeding up or slowing down clips requires "
                "frame re-encoding; use --mode auto or --mode reencode)."
            )
        if needs_video_extension:
            raise ValueError(
                f"Cannot use --mode copy: audio ({total_duration:.2f}s) is longer than the stitched video "
                f"({video_duration:.2f}s) and the last frame must be held (use --mode auto or --mode reencode, "
                "or pass --no-extend-to-audio)."
            )
        resolved_mode = "copy"
    elif requested_mode == "reencode":
        resolved_mode = "reencode"
    else:
        # auto mode
        can_copy = _can_stream_copy_video(
            probed_clips,
            crossfade_seconds=crossfade_seconds,
            explicit_width=width_override,
            explicit_height=height_override,
            explicit_fps=fps_override,
        )
        resolved_mode = (
            "copy"
            if (can_copy and not mixed_clip_audio_needs_synthesis and not needs_video_extension)
            else "reencode"
        )

    # 5. Resolve output MP4 path & manifest path under <base_dir>/output/stitched/
    output_name = _slugify_name(
        output_name_override
        or _normalize_optional_str(raw_config.get("output_name"))
        or inferred_name
    )
    if output_override is not None:
        output_path = output_override.expanduser().resolve()
    else:
        target_dir = (
            output_dir_override.expanduser().resolve()
            if output_dir_override is not None
            else (base_dir.resolve() / "output" / "stitched")
        )
        output_path = target_dir / f"{output_name}.mp4"

    manifest_path = output_path.with_suffix(".manifest.json")

    return StitchPlan(
        clips=probed_clips,
        output_path=output_path,
        manifest_path=manifest_path,
        resolved_mode=resolved_mode,
        requested_mode=requested_mode,
        crossfade_seconds=crossfade_seconds,
        transition=transition,
        target_width=target_width,
        target_height=target_height,
        target_fps=target_fps,
        total_duration_seconds=total_duration,
        keep_clip_audio=keep_clip_audio,
        clip_audio_volume=clip_audio_volume,
        voiceover_path=voiceover_path,
        voiceover_volume=voiceover_volume,
        voiceover_delay_seconds=voiceover_delay_seconds,
        music_path=music_path,
        music_volume=music_volume,
        loop_music=loop_music,
        music_fade_out_seconds=music_fade_out_seconds,
        crf=crf,
        preset=preset,
        smooth_slowmo=smooth_slowmo,
        video_duration_seconds=video_duration,
        extend_to_audio=extend_to_audio,
        music_start_seconds=music_start_seconds,
        music_duration_seconds=music_duration_seconds,
        extend_mode=extend_mode,
    )


def execute_stitch_plan(plan: StitchPlan, *, dry_run: bool = False) -> Path:
    """Execute `plan` via `ffmpeg` (or print the command when `dry_run=True`) and save manifest."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        if dry_run:
            ffmpeg_bin = "ffmpeg"
        else:
            raise RuntimeError(
                "Required tool 'ffmpeg' was not found on PATH. "
                "Install ffmpeg first (e.g. 'brew install ffmpeg' on macOS or 'sudo apt-get install ffmpeg' on Ubuntu)."
            )

    temp_concat_file: Path | None = None
    try:
        if plan.resolved_mode == "copy":
            if dry_run:
                temp_concat_file = plan.output_path.parent / f".{plan.output_path.stem}_concat.txt"
            else:
                plan.output_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix="_concat.txt",
                    prefix=".stitch_",
                    dir=str(plan.output_path.parent),
                    delete=False,
                    encoding="utf-8",
                ) as tf:
                    tf.write("\n".join(_format_concat_entry(c.path) for c in plan.clips) + "\n")
                    temp_concat_file = Path(tf.name)

        cmd = build_ffmpeg_command(
            plan,
            ffmpeg_bin=ffmpeg_bin,
            concat_list_path=temp_concat_file,
        )

        if dry_run:
            print("Dry run — constructed ffmpeg command:")
            print("  " + " ".join(shlex.quote(part) for part in cmd))
            return plan.output_path

        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"Stitching {len(plan.clips)} clip(s) "
            f"[mode={plan.resolved_mode}, crossfade={plan.crossfade_seconds:.2f}s, "
            f"expected_duration={plan.total_duration_seconds:.2f}s] -> {plan.output_path}"
        )

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            stderr_tail = "\n".join((proc.stderr or "").strip().splitlines()[-20:])
            raise RuntimeError(
                f"ffmpeg exited with status {proc.returncode}:\n{stderr_tail}"
            )

        manifest_payload = {
            "output_video": str(plan.output_path),
            "total_clips": len(plan.clips),
            "total_duration_seconds": plan.total_duration_seconds,
            "requested_mode": plan.requested_mode,
            "resolved_mode": plan.resolved_mode,
            "crossfade_seconds": plan.crossfade_seconds,
            "transition": plan.transition if plan.crossfade_seconds > 0 else None,
            "smooth_slowmo": plan.smooth_slowmo,
            "video_duration_seconds": plan.video_duration_seconds,
            "extend_to_audio": plan.extend_to_audio,
            "extend_mode": plan.extend_mode,
            "canvas": {
                "width": plan.target_width,
                "height": plan.target_height,
                "fps": plan.target_fps,
            },
            "audio": {
                "keep_clip_audio": plan.keep_clip_audio,
                "clip_audio_volume": plan.clip_audio_volume,
                "voiceover_path": str(plan.voiceover_path) if plan.voiceover_path else None,
                "voiceover_volume": plan.voiceover_volume if plan.voiceover_path else None,
                "voiceover_delay_seconds": (
                    plan.voiceover_delay_seconds if plan.voiceover_path else None
                ),
                "music_path": str(plan.music_path) if plan.music_path else None,
                "music_volume": plan.music_volume if plan.music_path else None,
                "loop_music": plan.loop_music if plan.music_path else None,
                "music_fade_out_seconds": (
                    plan.music_fade_out_seconds if plan.music_path else None
                ),
                "music_start_seconds": plan.music_start_seconds if plan.music_path else None,
                "music_duration_seconds": plan.music_duration_seconds if plan.music_path else None,
            },
            "clips": [
                {
                    "index": idx,
                    "path": str(c.path),
                    "filename": c.path.name,
                    "source_duration_seconds": round(c.duration, 4),
                    "speed": round(c.speed, 4),
                    "duration_seconds": round(effective_clip_duration(c), 4),
                    "width": c.width,
                    "height": c.height,
                    "fps": c.fps,
                    "video_codec": c.video_codec,
                    "has_audio": c.has_audio,
                }
                for idx, c in enumerate(plan.clips, start=1)
            ],
        }
        plan.manifest_path.write_text(
            json.dumps(manifest_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Stitched video saved to: {plan.output_path}")
        print(f"Stitch manifest written to: {plan.manifest_path}")
        return plan.output_path
    finally:
        if temp_concat_file is not None and not dry_run and temp_concat_file.exists():
            try:
                temp_concat_file.unlink()
            except OSError:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Programmatically stitch video clips together from a folder, clip list, concat_list.txt, "
            "or JSON project config — with optional crossfade transitions, voiceover, and background music."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help=(
            "Either a .json stitch config file, a clips folder (or series name under output/video_series/), "
            "a concat_list.txt file, or 2+ video clip paths."
        ),
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit ordered list of 2+ video clip paths to stitch.",
    )
    parser.add_argument(
        "--clips-dir",
        type=Path,
        default=None,
        help="Directory containing video clips (uses manifest.json / concat_list.txt / sorted filenames).",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help="Base filename stem under output/stitched/<output_name>.mp4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Custom output folder (defaults to <base_dir>/output/stitched/).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Exact output .mp4 file path (overrides --output-dir and --output-name).",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_MODES),
        default=None,
        help="Stitch mode: 'auto' (default), 'copy' (lossless stream copy), or 'reencode' (H.264 filter_complex).",
    )
    parser.add_argument(
        "--crossfade",
        type=float,
        default=None,
        help="Crossfade overlap duration in seconds between consecutive clips (e.g. 0.5; 0 for hard cuts).",
    )
    parser.add_argument(
        "--transition",
        default=None,
        help="ffmpeg xfade transition name when --crossfade > 0 (default: 'fade'; e.g. 'dissolve', 'wipeleft', 'fadeblack').",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Uniform playback speed multiplier for all clips before stitching (e.g. 1.5 for 1.5x faster, 0.5 for half-speed slow-mo).",
    )
    parser.add_argument(
        "--speeds",
        nargs="+",
        default=None,
        help=(
            "Per-clip playback speed multipliers before stitching: pass positional values "
            "(e.g. '--speeds 1.0 0.5 1.5') or sparse 1-based overrides (e.g. '--speeds 2=0.5 3=1.5')."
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
        help="Disable optical-flow motion interpolation on slowed-down clips (default).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Target canvas width in pixels when re-encoding (defaults to first clip's width or 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Target canvas height in pixels when re-encoding (defaults to first clip's height or 720).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Target framerate when re-encoding (defaults to first clip's fps or 24).",
    )

    clip_audio_group = parser.add_mutually_exclusive_group()
    clip_audio_group.add_argument(
        "--keep-clip-audio",
        dest="keep_clip_audio",
        action="store_true",
        default=None,
        help="Preserve (and crossfade/mix) original audio streams from input video clips.",
    )
    clip_audio_group.add_argument(
        "--no-keep-clip-audio",
        "--mute-clip-audio",
        dest="keep_clip_audio",
        action="store_false",
        default=None,
        help="Mute/strip original audio streams from input video clips.",
    )
    parser.add_argument(
        "--clip-audio-volume",
        type=float,
        default=None,
        help="Volume multiplier for original clip audio when kept (default: 1.0).",
    )

    parser.add_argument(
        "--voiceover",
        default=None,
        help="Optional voiceover audio file path (e.g. output/tts/sample_tts_request.mp3).",
    )
    parser.add_argument(
        "--voiceover-volume",
        type=float,
        default=None,
        help="Voiceover volume multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--voiceover-delay",
        type=float,
        default=None,
        help="Delay in seconds before voiceover starts playing (default: 0.0).",
    )

    parser.add_argument(
        "--music",
        default=None,
        help="Optional background music file path (e.g. output/music/sample_composition_plan.mp3).",
    )
    parser.add_argument(
        "--music-volume",
        type=float,
        default=None,
        help="Background music volume multiplier (default: 0.2).",
    )
    loop_group = parser.add_mutually_exclusive_group()
    loop_group.add_argument(
        "--loop-music",
        dest="loop_music",
        action="store_true",
        default=None,
        help="Loop background music seamlessly if shorter than total video duration (default).",
    )
    loop_group.add_argument(
        "--no-loop-music",
        dest="loop_music",
        action="store_false",
        default=None,
        help="Do not loop background music if shorter than total video duration.",
    )
    parser.add_argument(
        "--music-fade-out",
        type=float,
        default=None,
        help="Fade-out duration in seconds at the end of the background music track (default: 1.5).",
    )

    parser.add_argument(
        "--music-start",
        type=float,
        default=None,
        help="Seconds into the final video at which the background music begins (default: 0).",
    )
    parser.add_argument(
        "--music-duration",
        type=float,
        default=None,
        help=(
            "Play background music for exactly this many seconds (looped or trimmed, faded out at the end "
            "of the window). Defaults to the full video length."
        ),
    )
    extend_group = parser.add_mutually_exclusive_group()
    extend_group.add_argument(
        "--extend-to-audio",
        dest="extend_to_audio",
        action="store_true",
        default=None,
        help="Hold the last video frame so the video lasts as long as the voiceover / timed music (default).",
    )
    extend_group.add_argument(
        "--no-extend-to-audio",
        dest="extend_to_audio",
        action="store_false",
        default=None,
        help="Trim audio to the stitched video length instead of extending the video.",
    )
    parser.add_argument(
        "--extend-mode",
        choices=sorted(VALID_EXTEND_MODES),
        default=None,
        help=(
            "How to lengthen the video when audio is longer than the clips: 'hold' the last frame (default), "
            "'loop' the whole sequence, 'slow' every clip down to fit, or 'generate' new clips "
            "(produce_video.py only; stitch_videos.py falls back to hold)."
        ),
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=None,
        help="H.264 Constant Rate Factor quality when re-encoding (lower = higher quality; default: 18).",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="H.264 encoding speed preset when re-encoding (default: 'medium').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the constructed ffmpeg command without executing it.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()

    if not args.inputs and not args.clips and args.clips_dir is None:
        print(
            "Error: Provide a stitch JSON file, a folder of clips, 2+ clip files, "
            "or --clips-dir / --clips.",
            file=sys.stderr,
        )
        return 2

    raw_config: dict[str, Any] = {}
    explicit_clips: list[Path] | None = list(args.clips) if args.clips else None
    clips_dir_override: Path | None = args.clips_dir
    base_dir = cwd
    default_output_name = "stitched_video"

    try:
        if len(args.inputs) == 1:
            single_raw = args.inputs[0]
            single_cand = Path(single_raw).expanduser()

            if single_cand.suffix.lower() == ".json":
                resolved_json = single_cand.resolve()
                if not resolved_json.is_file():
                    print(f"Error: Stitch JSON file not found: {resolved_json}", file=sys.stderr)
                    return 1
                loaded = json.loads(resolved_json.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    print("Error: Stitch JSON root must be a JSON object.", file=sys.stderr)
                    return 1
                raw_config = loaded
                base_dir = resolved_json.parent
                default_output_name = resolved_json.stem
            elif single_cand.suffix.lower() == ".txt":
                resolved_txt = _resolve_media_file(
                    single_cand,
                    search_roots=[cwd, script_dir],
                    category_subdirs=("video_series", "video"),
                    label="Concat list",
                )
                raw_config = {"concat_list": str(resolved_txt)}
                base_dir = _infer_base_dir_from_media_path(resolved_txt)
                default_output_name = resolved_txt.parent.name
            elif single_cand.suffix.lower() in VIDEO_EXTENSIONS:
                print(
                    "Error: Stitching requires at least 2 video clips (only 1 video file was given).",
                    file=sys.stderr,
                )
                return 2
            else:
                resolved_dir = _resolve_clips_directory(
                    single_cand,
                    search_roots=[cwd, script_dir],
                )
                if clips_dir_override is None and explicit_clips is None:
                    clips_dir_override = resolved_dir
                base_dir = _infer_base_dir_from_media_path(resolved_dir)
                default_output_name = resolved_dir.name
        elif len(args.inputs) >= 2:
            if explicit_clips is not None:
                print(
                    "Error: Pass clip paths either positionally OR via --clips, not both.",
                    file=sys.stderr,
                )
                return 2
            explicit_clips = [Path(item) for item in args.inputs]
            first_resolved = _resolve_media_file(
                explicit_clips[0],
                search_roots=[cwd, script_dir],
                category_subdirs=("video_series", "video"),
                label="Video clip",
            )
            base_dir = _infer_base_dir_from_media_path(first_resolved)
            default_output_name = f"{first_resolved.parent.name}_stitched"
        elif clips_dir_override is not None:
            resolved_dir = _resolve_clips_directory(
                clips_dir_override,
                search_roots=[cwd, script_dir],
            )
            clips_dir_override = resolved_dir
            base_dir = _infer_base_dir_from_media_path(resolved_dir)
            default_output_name = resolved_dir.name
        elif explicit_clips is not None:
            first_resolved = _resolve_media_file(
                explicit_clips[0],
                search_roots=[cwd, script_dir],
                category_subdirs=("video_series", "video"),
                label="Video clip",
            )
            base_dir = _infer_base_dir_from_media_path(first_resolved)
            default_output_name = f"{first_resolved.parent.name}_stitched"

        plan = prepare_stitch_plan(
            raw_config,
            base_dir=base_dir,
            script_dir=script_dir,
            default_output_name=default_output_name,
            explicit_clip_paths=explicit_clips,
            clips_dir_override=clips_dir_override,
            output_override=args.output,
            output_dir_override=args.output_dir,
            output_name_override=args.output_name,
            mode_override=args.mode,
            crossfade_override=args.crossfade,
            transition_override=args.transition,
            width_override=args.width,
            height_override=args.height,
            fps_override=args.fps,
            keep_clip_audio_override=args.keep_clip_audio,
            clip_audio_volume_override=args.clip_audio_volume,
            voiceover_override=args.voiceover,
            voiceover_volume_override=args.voiceover_volume,
            voiceover_delay_override=args.voiceover_delay,
            music_override=args.music,
            music_volume_override=args.music_volume,
            loop_music_override=args.loop_music,
            music_fade_out_override=args.music_fade_out,
            crf_override=args.crf,
            preset_override=args.preset,
            speed_override=args.speed,
            speeds_override=args.speeds,
            smooth_slowmo_override=args.smooth_slowmo,
            music_start_override=args.music_start,
            music_duration_override=args.music_duration,
            extend_to_audio_override=args.extend_to_audio,
            extend_mode_override=args.extend_mode,
            dry_run=args.dry_run,
        )
        execute_stitch_plan(plan, dry_run=args.dry_run)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
