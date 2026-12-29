#!/usr/bin/env python3
"""Standalone Python 3 script for Google Gemini Omni 1.2 Flash (and Vertex Veo) video generation.

Zero external dependencies (uses Python standard library only, with automatic macOS SSL CA &
Keychain support). Defaults to `gemini-omni-1.2-flash` via the Gemini Interactions API
(`POST /v1beta/interactions`), while preserving `:predictLongRunning` compatibility for Vertex AI
`veo-*` endpoints.

Supports:
  - Text-to-video (no reference frames; 3s–15s)
  - Start-frame animation (`start_image_path` / `--start-image`; 3s–15s)
  - Start + End frame interpolation (`start_image_path` + `end_image_path` / `--end-image`; 3s–10s)
  - End-frame reference (`end_image_path` / `--end-image`)
  - Configurable clip duration (`duration_seconds` / `--duration`, e.g. 3..15 seconds, default 8)
  - Configurable resolution (`360p`, `720p`, `1080p`, `4k`) and aspect ratio (`16:9`, `9:16`)
  - Single-clip JSON, direct CLI `--prompt` mode (no JSON required), OR multi-clip `"clips": [...]`
    batch JSON (ideal for turning `generate_image_series.py` frames `step_01..step_0N` into clips).

Outputs are saved into `<base_dir>/output/video/` (or `<base_dir>/output/video/<batch_name>/` for
multi-clip batches).

Usage:
    export GEMINI_API_KEY="your_gemini_api_key"

    # 1. From a JSON file (single clip or multi-clip "clips" array):
    python3 scripts/generate_veo_video.py scripts/sample_veo_video.json

    # 2. With start + end reference frames and duration from CLI:
    python3 scripts/generate_veo_video.py \
      --prompt "Smooth golden-hour lighting transition across the creator desk" \
      --start-image scripts/output/image_series/studio_day_to_night/step_02.png \
      --end-image scripts/output/image_series/studio_day_to_night/step_03.png \
      --duration 8
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_VIDEO_MODEL_ID = "gemini-omni-1.2-flash"
DEFAULT_VEO_MODEL_ID = DEFAULT_VIDEO_MODEL_ID
VALID_VIDEO_ASPECT_RATIOS = {"16:9", "9:16"}
VALID_VIDEO_RESOLUTIONS = {"360p", "720p", "1080p", "4k"}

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
    json_dir: Path,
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
            json_dir,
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
    return cleaned or "clip"


def _resolve_frame_image_path(
    raw_source: str | Path,
    *,
    json_dir: Path,
    role_label: str,
) -> Path:
    """Resolve a start or end reference image path across `<json_dir>`, `output/images/`, `output/image_series/`, and CWD."""
    raw_ref = Path(raw_source).expanduser()
    if raw_ref.is_absolute():
        ref_path = raw_ref
    else:
        candidates = [
            (json_dir / raw_ref).resolve(),
            (json_dir / "output" / "images" / raw_ref).resolve(),
            (json_dir / "output" / "image_series" / raw_ref).resolve(),
            raw_ref.resolve(),
        ]
        ref_path = next((cand for cand in candidates if cand.is_file()), candidates[0])

    if not ref_path.is_file():
        raise FileNotFoundError(f"{role_label} image file not found: {ref_path}")
    return ref_path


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


def _encode_veo_frame(image_path: Path) -> dict[str, str]:
    """Encode an image file into Veo's `predictLongRunning` frame structure (`bytesBase64Encoded` + `mimeType`)."""
    guessed_mime, _ = mimetypes.guess_type(image_path.name)
    return {
        "bytesBase64Encoded": base64.b64encode(image_path.read_bytes()).decode("ascii"),
        "mimeType": guessed_mime or "image/png",
    }


def _encode_omni_image_item(image_path: Path) -> dict[str, str]:
    """Encode an image file into an Interactions API `input` content item (`type='image'`)."""
    guessed_mime, _ = mimetypes.guess_type(image_path.name)
    return {
        "type": "image",
        "mime_type": guessed_mime or "image/png",
        "data": base64.b64encode(image_path.read_bytes()).decode("ascii"),
    }


def _pick_first_value(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        val = data.get(key)
        if val is not None and str(val).strip() != "":
            return val
    return None


def build_veo_video_payload(
    raw_data: Any,
    *,
    json_dir: Path,
    base_url: str = DEFAULT_BASE_URL,
    cli_prompt: str | None = None,
    cli_model_id: str | None = None,
    cli_aspect_ratio: str | None = None,
    cli_duration_seconds: int | None = None,
    cli_resolution: str | None = None,
    cli_start_image: Path | None = None,
    cli_end_image: Path | None = None,
    cli_reference_image: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build `(model_id, api_payload)` for either Gemini Omni (`/v1beta/interactions`) or Vertex Veo (`:predictLongRunning`)."""
    if not isinstance(raw_data, dict):
        raise ValueError("Video clip configuration must be a JSON object.")

    raw_model = str(cli_model_id or raw_data.get("model_id") or DEFAULT_VIDEO_MODEL_ID).strip()
    model_id = normalize_video_model_id(raw_model, base_url=base_url)
    use_omni = is_omni_interactions_model(model_id)

    # Pass-through raw payloads if already pre-formatted
    if not use_omni and "instances" in raw_data and isinstance(raw_data["instances"], list):
        payload = {k: v for k, v in raw_data.items() if k != "model_id"}
        return model_id, payload
    if use_omni and "input" in raw_data and "prompt" not in raw_data and cli_prompt is None:
        payload = {"model": model_id, **{k: v for k, v in raw_data.items() if k != "model_id"}}
        return model_id, payload

    prompt = str(cli_prompt if cli_prompt is not None else raw_data.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Video configuration must include a non-empty 'prompt' string.")

    aspect_ratio = str(cli_aspect_ratio or raw_data.get("aspect_ratio") or "16:9").strip()
    if aspect_ratio not in VALID_VIDEO_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported aspect_ratio '{aspect_ratio}'. Choose from {sorted(VALID_VIDEO_ASPECT_RATIOS)}."
        )

    raw_duration = (
        cli_duration_seconds
        if cli_duration_seconds is not None
        else _pick_first_value(raw_data, ("duration_seconds", "duration"))
    )
    if isinstance(raw_duration, str) and raw_duration.strip().lower().endswith("s"):
        duration_seconds = int(raw_duration.strip()[:-1])
    else:
        duration_seconds = int(raw_duration if raw_duration is not None else 8)

    # Resolve optional start & end frame paths
    start_img_source = (
        cli_start_image
        or cli_reference_image
        or _pick_first_value(
            raw_data,
            ("start_image_path", "start_image", "first_frame_path", "reference_image_path"),
        )
    )
    start_path = (
        _resolve_frame_image_path(start_img_source, json_dir=json_dir, role_label="Start frame")
        if start_img_source is not None
        else None
    )

    end_img_source = cli_end_image or _pick_first_value(
        raw_data,
        ("end_image_path", "end_image", "last_frame_path"),
    )
    end_path = (
        _resolve_frame_image_path(end_img_source, json_dir=json_dir, role_label="End frame")
        if end_img_source is not None
        else None
    )

    raw_resolution = cli_resolution or raw_data.get("resolution")
    resolution: str | None = None
    if raw_resolution:
        resolution = str(raw_resolution).strip()
        if resolution not in VALID_VIDEO_RESOLUTIONS:
            raise ValueError(
                f"Unsupported resolution '{resolution}'. Choose from {sorted(VALID_VIDEO_RESOLUTIONS)}."
            )

    if use_omni:
        if not (3 <= duration_seconds <= 15):
            raise ValueError(
                f"duration_seconds ({duration_seconds}) for {model_id} must be between 3 and 15 seconds."
            )
        if start_path is not None and end_path is not None and duration_seconds > 10:
            raise ValueError(
                f"First + last frame interpolation on {model_id} supports durations from 3 to 10 seconds "
                f"(got {duration_seconds}s)."
            )

        negative_prompt = str(raw_data["negative_prompt"]).strip() if raw_data.get("negative_prompt") else ""
        effective_prompt = f"{prompt}\nAvoid: {negative_prompt}" if negative_prompt else prompt

        response_format: dict[str, Any] = {
            "type": "video",
            "aspect_ratio": aspect_ratio,
            "duration": f"{duration_seconds}s",
        }
        if resolution:
            response_format["resolution"] = resolution

        generation_config: dict[str, Any] = {}
        if raw_data.get("seed") is not None:
            generation_config["seed"] = int(raw_data["seed"])

        if start_path is not None and end_path is not None:
            input_payload: Any = [
                _encode_omni_image_item(start_path),
                _encode_omni_image_item(end_path),
                {"type": "text", "text": effective_prompt},
            ]
            generation_config["video_config"] = {"task": "image_to_video"}
        elif start_path is not None:
            input_payload = [
                _encode_omni_image_item(start_path),
                {"type": "text", "text": effective_prompt},
            ]
            generation_config["video_config"] = {"task": "image_to_video"}
        elif end_path is not None:
            end_guided_prompt = (
                f"{effective_prompt}\n"
                "Animate the scene so the final frame lands seamlessly on the provided reference image."
            )
            input_payload = [
                _encode_omni_image_item(end_path),
                {"type": "text", "text": end_guided_prompt},
            ]
        else:
            input_payload = effective_prompt

        omni_body: dict[str, Any] = {
            "model": model_id,
            "input": input_payload,
            "response_format": response_format,
        }
        if generation_config:
            omni_body["generation_config"] = generation_config
        return model_id, omni_body

    # Vertex / legacy Veo `:predictLongRunning` schema
    if not (4 <= duration_seconds <= 16):
        raise ValueError(f"duration_seconds ({duration_seconds}) must be between 4 and 16 seconds.")

    instance: dict[str, Any] = {"prompt": prompt}
    if start_path is not None:
        instance["image"] = _encode_veo_frame(start_path)
    if end_path is not None:
        instance["lastFrame"] = _encode_veo_frame(end_path)

    parameters: dict[str, Any] = {
        "aspectRatio": aspect_ratio,
        "durationSeconds": duration_seconds,
    }
    if resolution:
        parameters["resolution"] = resolution
    if raw_data.get("negative_prompt"):
        parameters["negativePrompt"] = str(raw_data["negative_prompt"])
    if raw_data.get("person_generation"):
        parameters["personGeneration"] = str(raw_data["person_generation"])
    if raw_data.get("seed") is not None:
        parameters["seed"] = int(raw_data["seed"])

    return model_id, {"instances": [instance], "parameters": parameters}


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
    req = urllib.request.Request(
        uri,
        headers={"x-goog-api-key": api_key},
        method="GET",
    )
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
    """Extract MP4 bytes from a completed video response (Omni interaction or Veo operation)."""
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


def _describe_frame_mode(instance: dict[str, Any]) -> str:
    has_start = "image" in instance
    has_end = "lastFrame" in instance
    if has_start and has_end:
        return "start+end frame interpolation"
    if has_start:
        return "start-frame image-to-video"
    if has_end:
        return "end-frame video"
    return "text-to-video"


def _describe_omni_payload_mode(payload: dict[str, Any]) -> tuple[str, str]:
    inp = payload.get("input")
    image_count = (
        sum(1 for x in inp if isinstance(x, dict) and x.get("type") == "image")
        if isinstance(inp, list)
        else 0
    )
    has_i2v_task = (
        ((payload.get("generation_config") or {}).get("video_config") or {}).get("task")
        == "image_to_video"
    )
    if image_count >= 2:
        mode = "start+end frame interpolation"
    elif image_count == 1 and has_i2v_task:
        mode = "start-frame image-to-video"
    elif image_count == 1:
        mode = "end-frame guided video"
    else:
        mode = "text-to-video"
    dur = str((payload.get("response_format") or {}).get("duration") or "10s")
    return mode, dur


def _extract_payload_duration_seconds(payload: dict[str, Any]) -> int | None:
    if "parameters" in payload:
        val = (payload.get("parameters") or {}).get("durationSeconds")
        return int(val) if val is not None else None
    dur_str = str((payload.get("response_format") or {}).get("duration") or "")
    if dur_str.endswith("s") and dur_str[:-1].isdigit():
        return int(dur_str[:-1])
    return None


def _run_veo_clip_operation(
    *,
    resolved_model: str,
    payload: dict[str, Any],
    target_path: Path,
    api_key: str,
    base_url: str,
    ssl_ctx: ssl.SSLContext,
    poll_interval_seconds: float,
    max_wait_seconds: float,
    timeout_seconds: float,
    clip_prefix: str = "",
) -> tuple[Path, str]:
    """Execute a video generation request (Gemini Omni `/interactions` or Vertex Veo `:predictLongRunning`)."""
    if is_omni_interactions_model(resolved_model):
        interactions_base = _interactions_api_base(base_url)
        create_url = f"{interactions_base}/interactions"
        mode_label, dur_label = _describe_omni_payload_mode(payload)
        print(
            f"{clip_prefix}Starting Gemini Omni ({mode_label}, duration={dur_label}, "
            f"model={resolved_model}) via {create_url} ..."
        )
        interaction_data = _http_json(
            "POST",
            create_url,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
        interaction_id = str(interaction_data.get("id") or "interaction")
        status = str(interaction_data.get("status") or "completed").lower()

        started = time.monotonic()
        deadline = started + max_wait_seconds
        while status in {"in_progress", "pending", "processing", "queued"}:
            if not interaction_data.get("id"):
                raise RuntimeError(
                    f"Interaction returned status='{status}' without an 'id': "
                    f"{json.dumps(interaction_data)[:400]}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Interaction '{interaction_id}' did not finish within {max_wait_seconds:.0f}s."
                )
            elapsed = time.monotonic() - started
            print(
                f"  {clip_prefix}Waiting for interaction '{interaction_id}' "
                f"(status={status}, {elapsed:.0f}s elapsed) ..."
            )
            if poll_interval_seconds > 0:
                time.sleep(poll_interval_seconds)
            interaction_data = _http_json(
                "GET",
                f"{interactions_base}/interactions/{urllib.parse.quote(interaction_id, safe='-_')}",
                api_key=api_key,
                ssl_ctx=ssl_ctx,
                timeout_seconds=timeout_seconds,
            )
            status = str(interaction_data.get("status") or "completed").lower()

        if status in {"failed", "cancelled", "canceled"} or "error" in interaction_data:
            err = interaction_data.get("error")
            msg = err.get("message") if isinstance(err, dict) else (str(err) if err else status)
            raise RuntimeError(f"Gemini Omni interaction failed: {msg}")

        video_bytes = extract_omni_interaction_video_bytes(
            interaction_data,
            api_key=api_key,
            ssl_ctx=ssl_ctx,
            timeout_seconds=timeout_seconds,
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(video_bytes)
        print(
            f"{clip_prefix}Saved generated video to: {target_path} "
            f"({len(video_bytes):,} bytes, id={interaction_id})"
        )
        return target_path, interaction_id

    # Vertex / legacy Veo `:predictLongRunning` flow
    clean_base = base_url.rstrip("/")
    encoded_model = urllib.parse.quote(resolved_model, safe="-_.")
    start_url = f"{clean_base}/models/{encoded_model}:predictLongRunning"

    instance = (payload.get("instances") or [{}])[0]
    duration_sec = (payload.get("parameters") or {}).get("durationSeconds", "?")
    mode_label = _describe_frame_mode(instance)

    print(
        f"{clip_prefix}Starting Google Veo ({mode_label}, duration={duration_sec}s) "
        f"via models/{resolved_model}:predictLongRunning ..."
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
        raise RuntimeError(f"Veo did not return an operation name: {json.dumps(start_data)[:400]}")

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
                f"Veo operation '{operation_name}' did not finish within {max_wait_seconds:.0f}s."
            )
        print(f"  {clip_prefix}Waiting for Veo operation '{operation_name}' ({elapsed:.0f}s elapsed) ...")
        if poll_interval_seconds > 0:
            time.sleep(poll_interval_seconds)

    if "error" in op_data:
        err = op_data["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"Veo operation failed: {msg}")

    video_bytes = extract_veo_video_bytes(
        op_data,
        api_key=api_key,
        ssl_ctx=ssl_ctx,
        timeout_seconds=timeout_seconds,
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(video_bytes)

    print(
        f"{clip_prefix}Saved generated video to: {target_path} "
        f"({len(video_bytes):,} bytes, operation={operation_name})"
    )
    return target_path, operation_name


def generate_video_clips(
    raw_data: Any,
    *,
    base_dir: Path,
    default_stem: str,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    prompt: str | None = None,
    model_id: str | None = None,
    aspect_ratio: str | None = None,
    duration_seconds: int | None = None,
    resolution: str | None = None,
    start_image: Path | None = None,
    end_image: Path | None = None,
    reference_image: Path | None = None,
    output_path: Path | None = None,
    output_dir: Path | None = None,
    poll_interval_seconds: float = 5.0,
    max_wait_seconds: float = 600.0,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 600.0,
) -> list[Path]:
    """Generate either a single video clip or a multi-clip batch (`"clips": [...]`)."""
    ssl_ctx = build_ssl_context(ca_bundle)

    # Multi-clip batch mode: `{"clips": [...]}` or a bare JSON array `[{...}, {...}]`
    is_batch = isinstance(raw_data, list) or (
        isinstance(raw_data, dict) and isinstance(raw_data.get("clips"), list)
    )
    if is_batch:
        top_defaults = raw_data if isinstance(raw_data, dict) else {}
        raw_clips: list[Any] = raw_data if isinstance(raw_data, list) else raw_data["clips"]
        if not raw_clips:
            raise ValueError("'clips' array must contain at least 1 clip object.")

        batch_name = _slugify_name(str(top_defaults.get("series_name") or default_stem))
        resolved_batch_dir = (
            output_dir.expanduser().resolve()
            if output_dir is not None
            else (base_dir.resolve() / "output" / "video" / batch_name)
        )
        resolved_batch_dir.mkdir(parents=True, exist_ok=True)

        inherited_keys = (
            "model_id",
            "aspect_ratio",
            "duration_seconds",
            "duration",
            "resolution",
            "negative_prompt",
            "person_generation",
        )
        total = len(raw_clips)
        pad_width = max(2, len(str(total)))
        saved_paths: list[Path] = []
        manifest_clips: list[dict[str, Any]] = []

        for idx, clip_item in enumerate(raw_clips, start=1):
            if not isinstance(clip_item, dict):
                raise ValueError(f"Clip #{idx} must be a JSON object.")
            merged_clip = {
                **{k: top_defaults[k] for k in inherited_keys if k in top_defaults},
                **clip_item,
            }
            resolved_model, payload = build_veo_video_payload(
                merged_clip,
                json_dir=base_dir,
                base_url=base_url,
                cli_model_id=model_id,
                cli_aspect_ratio=aspect_ratio,
                cli_duration_seconds=duration_seconds,
                cli_resolution=resolution,
            )

            raw_label = clip_item.get("name") or clip_item.get("label")
            suffix = f"_{_slugify_name(str(raw_label))}" if raw_label else ""
            clip_filename = f"clip_{str(idx).zfill(pad_width)}{suffix}.mp4"
            clip_target = resolved_batch_dir / clip_filename

            saved_path, op_name = _run_veo_clip_operation(
                resolved_model=resolved_model,
                payload=payload,
                target_path=clip_target,
                api_key=api_key,
                base_url=base_url,
                ssl_ctx=ssl_ctx,
                poll_interval_seconds=poll_interval_seconds,
                max_wait_seconds=max_wait_seconds,
                timeout_seconds=timeout_seconds,
                clip_prefix=f"[{idx}/{total}] ",
            )
            saved_paths.append(saved_path)
            manifest_clips.append(
                {
                    "clip": idx,
                    "model_id": resolved_model,
                    "prompt": merged_clip.get("prompt"),
                    "duration_seconds": _extract_payload_duration_seconds(payload),
                    "start_image": _pick_first_value(
                        merged_clip,
                        ("start_image_path", "start_image", "first_frame_path", "reference_image_path"),
                    ),
                    "end_image": _pick_first_value(
                        merged_clip,
                        ("end_image_path", "end_image", "last_frame_path"),
                    ),
                    "output_video": str(saved_path),
                    "operation_name": op_name,
                }
            )

        manifest_path = resolved_batch_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "series_name": batch_name,
                    "total_clips": total,
                    "output_dir": str(resolved_batch_dir),
                    "clips": manifest_clips,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Completed {total} video clip(s)! Manifest written to: {manifest_path}")
        return saved_paths

    # Single-clip mode
    resolved_model, payload = build_veo_video_payload(
        raw_data,
        json_dir=base_dir,
        base_url=base_url,
        cli_prompt=prompt,
        cli_model_id=model_id,
        cli_aspect_ratio=aspect_ratio,
        cli_duration_seconds=duration_seconds,
        cli_resolution=resolution,
        cli_start_image=start_image,
        cli_end_image=end_image,
        cli_reference_image=reference_image,
    )
    if output_path is not None:
        target_path = output_path.expanduser().resolve()
    else:
        resolved_out_dir = (
            output_dir.expanduser().resolve()
            if output_dir is not None
            else (base_dir.resolve() / "output" / "video")
        )
        clip_stem = _slugify_name(
            str((raw_data.get("name") if isinstance(raw_data, dict) else None) or default_stem)
        )
        target_path = resolved_out_dir / f"{clip_stem}.mp4"

    saved_path, _ = _run_veo_clip_operation(
        resolved_model=resolved_model,
        payload=payload,
        target_path=target_path,
        api_key=api_key,
        base_url=base_url,
        ssl_ctx=ssl_ctx,
        poll_interval_seconds=poll_interval_seconds,
        max_wait_seconds=max_wait_seconds,
        timeout_seconds=timeout_seconds,
    )
    return [saved_path]


def generate_and_download_video(
    request_file: Path,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    prompt: str | None = None,
    model_id: str | None = None,
    aspect_ratio: str | None = None,
    duration_seconds: int | None = None,
    resolution: str | None = None,
    start_image: Path | None = None,
    end_image: Path | None = None,
    reference_image: Path | None = None,
    output_path: Path | None = None,
    output_dir: Path | None = None,
    poll_interval_seconds: float = 5.0,
    max_wait_seconds: float = 600.0,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 600.0,
) -> Path:
    """Read `request_file`, generate video clip(s), and return the final saved MP4 path."""
    resolved_json = request_file.expanduser().resolve()
    if not resolved_json.is_file():
        raise FileNotFoundError(f"Video request JSON file not found: {resolved_json}")

    raw_data = json.loads(resolved_json.read_text(encoding="utf-8"))
    saved = generate_video_clips(
        raw_data,
        base_dir=resolved_json.parent,
        default_stem=resolved_json.stem,
        api_key=api_key,
        base_url=base_url,
        prompt=prompt,
        model_id=model_id,
        aspect_ratio=aspect_ratio,
        duration_seconds=duration_seconds,
        resolution=resolution,
        start_image=start_image,
        end_image=end_image,
        reference_image=reference_image,
        output_path=output_path,
        output_dir=output_dir,
        poll_interval_seconds=poll_interval_seconds,
        max_wait_seconds=max_wait_seconds,
        ca_bundle=ca_bundle,
        timeout_seconds=timeout_seconds,
    )
    return saved[-1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create Google Gemini Omni 1.2 Flash (or Vertex Veo) video clip(s) with optional start "
            "and/or end reference frames and configurable duration, saving MP4 output under output/video/."
        )
    )
    parser.add_argument(
        "request_json",
        nargs="?",
        type=Path,
        default=None,
        help="Path to video request JSON file (optional when --prompt is passed on the CLI).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Video prompt (overrides JSON prompt, or allows running without a JSON file).",
    )
    parser.add_argument(
        "--start-image",
        type=Path,
        default=None,
        help="Optional starting reference frame image path.",
    )
    parser.add_argument(
        "--end-image",
        "--last-frame",
        dest="end_image",
        type=Path,
        default=None,
        help="Optional ending reference frame image path.",
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        default=None,
        help="Alias for --start-image (kept for backward compatibility).",
    )
    parser.add_argument(
        "-d",
        "--duration",
        "--duration-seconds",
        dest="duration_seconds",
        type=int,
        default=None,
        help="Clip duration in seconds (3..15 for Omni 1.2 Flash, 3..10 when interpolating start+end; default: 8).",
    )
    parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="Override aspect_ratio (16:9 or 9:16).",
    )
    parser.add_argument(
        "--resolution",
        default=None,
        help="Optional output resolution (360p, 720p, 1080p, or 4k).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help=f"Override video model_id (default: {DEFAULT_VIDEO_MODEL_ID}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output MP4 file path (overrides --output-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output folder (defaults to <base_dir>/output/video/).",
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
        help="Maximum seconds to wait for video completion (default: 600).",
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
    if args.request_json is None and not (args.prompt and args.prompt.strip()):
        print(
            "Error: Provide either a JSON file path (e.g. scripts/sample_veo_video.json) "
            "or --prompt 'Your video prompt...'",
            file=sys.stderr,
        )
        return 2

    script_dir = Path(__file__).resolve().parent
    if args.request_json is not None:
        base_dir = args.request_json.expanduser().resolve().parent
    else:
        base_dir = Path.cwd().resolve()

    api_key = resolve_gemini_api_key(args.api_key, json_dir=base_dir, script_dir=script_dir)
    if not api_key:
        print(
            "Error: Missing Google Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your environment/.env or pass --api-key YOUR_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        if args.request_json is not None:
            generate_and_download_video(
                args.request_json,
                api_key=api_key,
                base_url=args.base_url,
                prompt=args.prompt,
                model_id=args.model_id,
                aspect_ratio=args.aspect_ratio,
                duration_seconds=args.duration_seconds,
                resolution=args.resolution,
                start_image=args.start_image,
                end_image=args.end_image,
                reference_image=args.reference_image,
                output_path=args.output,
                output_dir=args.output_dir,
                poll_interval_seconds=args.poll_interval,
                max_wait_seconds=args.max_wait,
                ca_bundle=args.ca_bundle,
                timeout_seconds=args.timeout,
            )
        else:
            generate_video_clips(
                {"prompt": args.prompt},
                base_dir=base_dir,
                default_stem="veo_clip",
                api_key=api_key,
                base_url=args.base_url,
                prompt=args.prompt,
                model_id=args.model_id,
                aspect_ratio=args.aspect_ratio,
                duration_seconds=args.duration_seconds,
                resolution=args.resolution,
                start_image=args.start_image,
                end_image=args.end_image,
                reference_image=args.reference_image,
                output_path=args.output,
                output_dir=args.output_dir,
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
