#!/usr/bin/env python3
"""Standalone Python 3 script to generate a sequential series of N chained images in one shot.

Each image in the series builds incrementally on the previous image:
  - Image 1 is generated from Prompt 1 with NO reference image (unless `--initial-reference` is set)
    and saved to disk (`step_01.png`).
  - Image 2 uses saved Image 1 as its reference image + Prompt 2, and is saved (`step_02.png`).
  - Image 3 uses saved Image 2 as its reference image + Prompt 3, and is saved (`step_03.png`).
  - ...
  - Image N uses saved Image (N-1) as its reference image + Prompt N, and is saved (`step_0N.png`).

All prompts (1..N) are supplied up-front in one shot — either via a JSON file or `--prompts` on the CLI —
and all generated images plus a `manifest.json` summary are saved inside their own dedicated folder
(`<base_dir>/output/image_series/<series_name>/`).

Zero external dependencies (Python 3 standard library only, with automatic macOS SSL CA & Keychain support).

Usage:
    export GEMINI_API_KEY="your_gemini_api_key"

    # From a JSON file containing N prompts:
    python3 scripts/generate_image_series.py scripts/sample_image_series.json

    # Or directly from CLI prompts in one shot:
    python3 scripts/generate_image_series.py --series-name cabin_seasons \
      --prompts "A wooden cabin in spring meadow" \
                "Same cabin and angle in bright summer with wildflowers" \
                "Same cabin and angle in autumn surrounded by golden leaves" \
                "Same cabin and angle in winter covered in fresh snow"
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
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_IMAGE_MODEL_ID = "gemini-2.5-flash-image"
VALID_ASPECT_RATIOS = {"1:1", "16:9", "9:16", "4:3", "3:4"}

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


class SeriesStepSpec(NamedTuple):
    """Normalized specification for a single prompt step in an N-image chained series."""

    index: int
    prompt: str
    aspect_ratio: str
    label: str | None = None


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
    return cleaned or "series"


def parse_series_definition(
    raw_data: Any,
    *,
    default_series_name: str,
    cli_series_name: str | None = None,
    cli_model_id: str | None = None,
    cli_aspect_ratio: str | None = None,
) -> tuple[str, str, str | None, list[SeriesStepSpec]]:
    """Parse JSON or CLI prompts into `(series_name, model_id, initial_ref_raw, steps)`.

    Accepts:
      1. `{"prompts": ["Prompt 1", "Prompt 2", ...], "aspect_ratio": "16:9", "model_id": "..."}`
      2. `{"steps": [{"prompt": "Prompt 1", "name": "morning"}, ...], ...}`
      3. Bare JSON array: `["Prompt 1", "Prompt 2", "Prompt 3", "Prompt 4"]`
    """
    top_obj: dict[str, Any] = {}
    if isinstance(raw_data, list):
        raw_items = raw_data
    elif isinstance(raw_data, dict):
        top_obj = raw_data
        if "prompts" in raw_data:
            raw_items = raw_data["prompts"]
        elif "steps" in raw_data:
            raw_items = raw_data["steps"]
        else:
            raise ValueError("Series JSON object must contain a 'prompts' (or 'steps') array.")
    else:
        raise ValueError("Series input must be a JSON object or a JSON array of prompts.")

    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("'prompts' must be a non-empty list of at least 1 prompt.")

    raw_model = str(cli_model_id or top_obj.get("model_id") or DEFAULT_IMAGE_MODEL_ID).strip()
    model_id = raw_model[len("models/") :] if raw_model.startswith("models/") else raw_model
    if model_id.lower().startswith("imagen-"):
        raise ValueError(
            f"Model '{model_id}' does not accept inline reference images for step-to-step chaining; "
            f"use a multimodal Gemini image model such as '{DEFAULT_IMAGE_MODEL_ID}'."
        )

    default_ar = str(cli_aspect_ratio or top_obj.get("aspect_ratio") or "16:9").strip()
    if default_ar not in VALID_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported aspect_ratio '{default_ar}'. Choose from {sorted(VALID_ASPECT_RATIOS)}."
        )

    series_name = _slugify_name(
        str(cli_series_name or top_obj.get("series_name") or default_series_name)
    )
    initial_ref = (
        str(top_obj["initial_reference_image_path"]).strip()
        if top_obj.get("initial_reference_image_path")
        else None
    )

    steps: list[SeriesStepSpec] = []
    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, str):
            prompt_text = item.strip()
            step_ar = default_ar
            step_label = None
        elif isinstance(item, dict):
            prompt_text = str(item.get("prompt", "")).strip()
            step_ar = str(cli_aspect_ratio or item.get("aspect_ratio") or default_ar).strip()
            raw_label = item.get("name") or item.get("label")
            step_label = _slugify_name(str(raw_label)) if raw_label else None
        else:
            raise ValueError(f"Step #{idx} must be a prompt string or an object with 'prompt'.")

        if not prompt_text:
            raise ValueError(f"Step #{idx} has an empty prompt.")
        if step_ar not in VALID_ASPECT_RATIOS:
            raise ValueError(
                f"Step #{idx} has unsupported aspect_ratio '{step_ar}'. "
                f"Choose from {sorted(VALID_ASPECT_RATIOS)}."
            )
        steps.append(
            SeriesStepSpec(
                index=idx,
                prompt=prompt_text,
                aspect_ratio=step_ar,
                label=step_label,
            )
        )

    return series_name, model_id, initial_ref, steps


def build_step_generate_payload(
    step: SeriesStepSpec,
    *,
    reference_image_path: Path | None,
) -> dict[str, Any]:
    """Build Gemini `:generateContent` payload, attaching `reference_image_path` when present."""
    parts: list[dict[str, Any]] = []
    if reference_image_path is not None:
        guessed_mime, _ = mimetypes.guess_type(reference_image_path.name)
        ref_bytes = reference_image_path.read_bytes()
        parts.append(
            {
                "inlineData": {
                    "mimeType": guessed_mime or "image/png",
                    "data": base64.b64encode(ref_bytes).decode("ascii"),
                }
            }
        )
    parts.append({"text": step.prompt})

    return {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": step.aspect_ratio},
        },
    }


def extract_image_bytes(data: dict[str, Any]) -> tuple[bytes, str]:
    """Extract `(image_bytes, mime_type)` from Gemini `:generateContent` response."""
    for candidate in data.get("candidates") or []:
        if candidate.get("finishReason") == "SAFETY":
            raise RuntimeError(
                "Image prompt was blocked by Google safety filters (finishReason=SAFETY)."
            )
        parts = (candidate.get("content") or {}).get("parts") or []
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                return base64.b64decode(inline["data"]), str(mime)

    raise RuntimeError(
        f"Google API response did not contain generated image bytes: {json.dumps(data)[:400]}"
    )


def infer_image_extension(mime_type: str) -> str:
    mt = mime_type.lower()
    if "webp" in mt:
        return ".webp"
    if "jpeg" in mt or "jpg" in mt:
        return ".jpg"
    return ".png"


def format_http_error(exc: urllib.error.HTTPError) -> str:
    raw_body = ""
    try:
        raw_body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        pass
    lines = [f"Google Image API returned HTTP {exc.code} ({exc.reason})."]
    if raw_body:
        lines.append(f"  Response: {raw_body[:600]}")
    return "\n".join(lines)


def _resolve_optional_seed_image(raw_ref: str | Path, base_dir: Path) -> Path:
    candidate = Path(raw_ref).expanduser()
    if candidate.is_absolute():
        resolved = candidate
    else:
        direct = (base_dir / candidate).resolve()
        images_out = (base_dir / "output" / "images" / candidate).resolve()
        resolved = direct if direct.is_file() or not images_out.is_file() else images_out
    if not resolved.is_file():
        raise FileNotFoundError(f"Initial reference image not found: {resolved}")
    return resolved


def generate_chained_series(
    raw_data: Any,
    *,
    base_dir: Path,
    default_series_name: str,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    series_name_override: str | None = None,
    model_id: str | None = None,
    aspect_ratio: str | None = None,
    initial_reference: Path | None = None,
    output_dir: Path | None = None,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 180.0,
) -> list[Path]:
    """Generate all N images sequentially, feeding each saved image into the next step as reference."""
    series_name, resolved_model, json_initial_ref, steps = parse_series_definition(
        raw_data,
        default_series_name=default_series_name,
        cli_series_name=series_name_override,
        cli_model_id=model_id,
        cli_aspect_ratio=aspect_ratio,
    )

    resolved_series_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else (base_dir.resolve() / "output" / "image_series" / series_name)
    )
    resolved_series_dir.mkdir(parents=True, exist_ok=True)

    current_ref_path: Path | None = None
    if initial_reference is not None:
        current_ref_path = _resolve_optional_seed_image(initial_reference, base_dir)
    elif json_initial_ref:
        current_ref_path = _resolve_optional_seed_image(json_initial_ref, base_dir)

    encoded_model = urllib.parse.quote(resolved_model, safe="-_.")
    endpoint = f"{base_url.rstrip('/')}/models/{encoded_model}:generateContent"
    ssl_ctx = build_ssl_context(ca_bundle)

    total_steps = len(steps)
    pad_width = max(2, len(str(total_steps)))
    saved_paths: list[Path] = []
    manifest_steps: list[dict[str, Any]] = []

    print(
        f"Starting chained {total_steps}-image series '{series_name}' "
        f"(model={resolved_model}) -> {resolved_series_dir}"
    )

    for step in steps:
        ref_desc = current_ref_path.name if current_ref_path is not None else "none (first frame)"
        print(f"  [{step.index}/{total_steps}] Generating (reference={ref_desc}) ...")

        payload = build_step_generate_payload(step, reference_image_path=current_ref_path)
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Step {step.index}/{total_steps} failed: {format_http_error(exc)}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Step {step.index}/{total_steps} network error calling {endpoint}: {exc.reason}"
            ) from exc

        image_bytes, mime_type = extract_image_bytes(resp_json)
        ext = infer_image_extension(mime_type)
        step_num = str(step.index).zfill(pad_width)
        filename = (
            f"step_{step_num}_{step.label}{ext}" if step.label else f"step_{step_num}{ext}"
        )
        step_output_path = resolved_series_dir / filename
        step_output_path.write_bytes(image_bytes)

        print(
            f"  [{step.index}/{total_steps}] Saved {step_output_path} "
            f"({len(image_bytes):,} bytes, {mime_type})"
        )

        manifest_steps.append(
            {
                "step": step.index,
                "prompt": step.prompt,
                "aspect_ratio": step.aspect_ratio,
                "reference_image": str(current_ref_path) if current_ref_path is not None else None,
                "output_image": str(step_output_path),
                "mime_type": mime_type,
                "bytes": len(image_bytes),
            }
        )

        saved_paths.append(step_output_path)
        # Chain saved image as the reference image for the next step (step + 1)
        current_ref_path = step_output_path

    manifest_path = resolved_series_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "series_name": series_name,
                "model_id": resolved_model,
                "total_images": total_steps,
                "output_dir": str(resolved_series_dir),
                "steps": manifest_steps,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Completed {total_steps}-image series! Manifest written to: {manifest_path}")
    return saved_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a sequential series of N images in one shot where image 1 has no reference "
            "and each subsequent image uses the previously saved image as its reference."
        )
    )
    parser.add_argument(
        "request_json",
        nargs="?",
        type=Path,
        default=None,
        help="Path to JSON file containing 'prompts' (optional when --prompts is supplied).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Pass N prompts directly on the command line in one shot (Prompt1 Prompt2 ... PromptN).",
    )
    parser.add_argument(
        "--series-name",
        default=None,
        help="Name for the dedicated output subfolder under output/image_series/<series_name>/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory (defaults to <base_dir>/output/image_series/<series_name>/).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help=f"Override Gemini image model_id (default: {DEFAULT_IMAGE_MODEL_ID}).",
    )
    parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="Override aspect_ratio for all steps (1:1, 16:9, 9:16, 4:3, 3:4).",
    )
    parser.add_argument(
        "--initial-reference",
        type=Path,
        default=None,
        help="Optional seed image for Step 1 (by default Step 1 has NO reference image).",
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
        default=180.0,
        help="Per-image HTTP timeout in seconds (default: 180).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.request_json is None and not args.prompts:
        print(
            "Error: Provide either a JSON file path (e.g. scripts/sample_image_series.json) "
            "or --prompts 'Prompt 1' 'Prompt 2' ...",
            file=sys.stderr,
        )
        return 2

    script_dir = Path(__file__).resolve().parent
    if args.request_json is not None:
        resolved_json = args.request_json.expanduser().resolve()
        if not resolved_json.is_file():
            print(f"Error: Series JSON file not found: {resolved_json}", file=sys.stderr)
            return 1
        base_dir = resolved_json.parent
        default_series_name = resolved_json.stem
        try:
            raw_data: Any = json.loads(resolved_json.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Error reading JSON file {resolved_json}: {exc}", file=sys.stderr)
            return 1
        if args.prompts:
            if isinstance(raw_data, dict):
                raw_data = {**raw_data, "prompts": list(args.prompts)}
            else:
                raw_data = list(args.prompts)
    else:
        base_dir = Path.cwd().resolve()
        default_series_name = "chained_series"
        raw_data = {"prompts": list(args.prompts)}

    api_key = resolve_gemini_api_key(args.api_key, base_dir=base_dir, script_dir=script_dir)
    if not api_key:
        print(
            "Error: Missing Google Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your environment/.env or pass --api-key YOUR_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        generate_chained_series(
            raw_data,
            base_dir=base_dir,
            default_series_name=default_series_name,
            api_key=api_key,
            base_url=args.base_url,
            series_name_override=args.series_name,
            model_id=args.model_id,
            aspect_ratio=args.aspect_ratio,
            initial_reference=args.initial_reference,
            output_dir=args.output_dir,
            ca_bundle=args.ca_bundle,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
