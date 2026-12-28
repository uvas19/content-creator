#!/usr/bin/env python3
"""Standalone Python 3 script for Google Gemini (Nano Banana) / Imagen ("Veo Images") generation.

Zero external dependencies (uses Python standard library only). Reads a JSON request file,
calls the Google Generative Language REST API (`:generateContent` for `gemini-*` image models or
`:predict` for `imagen-*` models), decodes the returned image, and saves it in the same directory
as the input JSON file (ready to be animated by `generate_veo_video.py`).

Usage:
    export GEMINI_API_KEY="your_gemini_api_key"
    python3 scripts/generate_veo_image.py scripts/sample_veo_image.json
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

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


def _is_imagen_model(model_id: str) -> bool:
    cleaned = model_id.strip().lower()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned.startswith("imagen-")


def build_image_request(
    raw_data: Any,
    *,
    json_dir: Path,
    cli_model_id: str | None = None,
    cli_aspect_ratio: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Build `(model_id, action_method, json_payload)` for Gemini `:generateContent` or Imagen `:predict`."""
    if not isinstance(raw_data, dict):
        raise ValueError("Image input JSON must be a JSON object.")

    raw_model = str(cli_model_id or raw_data.get("model_id") or DEFAULT_IMAGE_MODEL_ID).strip()
    model_id = raw_model[len("models/") :] if raw_model.startswith("models/") else raw_model

    # Allow raw upstream payloads (`contents` for Gemini or `instances` for Imagen) directly
    if "contents" in raw_data and isinstance(raw_data["contents"], list):
        payload = {k: v for k, v in raw_data.items() if k != "model_id"}
        return model_id, "generateContent", payload
    if "instances" in raw_data and isinstance(raw_data["instances"], list):
        payload = {k: v for k, v in raw_data.items() if k != "model_id"}
        return model_id, "predict", payload

    prompt = str(raw_data.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Image JSON must contain a non-empty 'prompt' string.")

    aspect_ratio = str(cli_aspect_ratio or raw_data.get("aspect_ratio") or "16:9").strip()
    if aspect_ratio not in VALID_ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported aspect_ratio '{aspect_ratio}'. Choose from {sorted(VALID_ASPECT_RATIOS)}."
        )

    if _is_imagen_model(model_id):
        params: dict[str, Any] = {
            "sampleCount": int(raw_data.get("sample_count", 1)),
            "aspectRatio": aspect_ratio,
        }
        if raw_data.get("person_generation"):
            params["personGeneration"] = raw_data["person_generation"]
        if raw_data.get("negative_prompt"):
            params["negativePrompt"] = raw_data["negative_prompt"]
        return (
            model_id,
            "predict",
            {
                "instances": [{"prompt": prompt}],
                "parameters": params,
            },
        )

    parts: list[dict[str, Any]] = [{"text": prompt}]
    ref_img_raw = raw_data.get("reference_image_path")
    if ref_img_raw:
        raw_ref = Path(str(ref_img_raw)).expanduser()
        if raw_ref.is_absolute():
            ref_path = raw_ref
        else:
            direct_candidate = (json_dir / raw_ref).resolve()
            images_out_candidate = (json_dir / "output" / "images" / raw_ref).resolve()
            ref_path = (
                direct_candidate
                if direct_candidate.is_file() or not images_out_candidate.is_file()
                else images_out_candidate
            )
        if not ref_path.is_file():
            raise FileNotFoundError(f"reference_image_path not found: {ref_path}")
        guessed_mime, _ = mimetypes.guess_type(ref_path.name)
        parts.append(
            {
                "inlineData": {
                    "mimeType": guessed_mime or "image/png",
                    "data": base64.b64encode(ref_path.read_bytes()).decode("ascii"),
                }
            }
        )

    return (
        model_id,
        "generateContent",
        {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        },
    )


def extract_image_bytes(data: dict[str, Any]) -> tuple[bytes, str]:
    """Extract `(image_bytes, mime_type)` from either Gemini `:generateContent` or Imagen `:predict`."""
    # 1. Gemini `:generateContent` response shape
    for candidate in data.get("candidates") or []:
        if candidate.get("finishReason") == "SAFETY":
            raise RuntimeError("Image prompt was blocked by Google safety filters (finishReason=SAFETY).")
        parts = (candidate.get("content") or {}).get("parts") or []
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                return base64.b64decode(inline["data"]), str(mime)

    # 2. Imagen `:predict` response shape
    for pred in data.get("predictions") or []:
        if isinstance(pred, dict) and pred.get("bytesBase64Encoded"):
            mime = pred.get("mimeType") or "image/png"
            return base64.b64decode(pred["bytesBase64Encoded"]), str(mime)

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


def generate_and_download_image(
    request_file: Path,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model_id: str | None = None,
    aspect_ratio: str | None = None,
    output_path: Path | None = None,
    output_dir: Path | None = None,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 180.0,
) -> Path:
    """Read `request_file`, call Google Gemini/Imagen API, and save image under `output/images/`."""
    resolved_json = request_file.expanduser().resolve()
    if not resolved_json.is_file():
        raise FileNotFoundError(f"Image request JSON file not found: {resolved_json}")

    raw_data = json.loads(resolved_json.read_text(encoding="utf-8"))
    resolved_model, action, payload = build_image_request(
        raw_data,
        json_dir=resolved_json.parent,
        cli_model_id=model_id,
        cli_aspect_ratio=aspect_ratio,
    )

    encoded_model = urllib.parse.quote(resolved_model, safe="-_.")
    endpoint = f"{base_url.rstrip('/')}/models/{encoded_model}:{action}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    ssl_ctx = build_ssl_context(ca_bundle)

    print(f"Generating image via models/{resolved_model}:{action} ...")

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(format_http_error(exc)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {endpoint}: {exc.reason}") from exc

    image_bytes, mime_type = extract_image_bytes(resp_json)
    ext = infer_image_extension(mime_type)
    if output_path is not None:
        target_path = output_path.expanduser().resolve()
    else:
        resolved_out_dir = (
            output_dir.expanduser().resolve()
            if output_dir is not None
            else (resolved_json.parent / "output" / "images")
        )
        target_path = resolved_out_dir / f"{resolved_json.stem}{ext}"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(image_bytes)

    print(f"Saved generated image to: {target_path} ({len(image_bytes):,} bytes, {mime_type})")
    return target_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a JSON file containing image generation prompt/options, "
            "call Google Gemini (Nano Banana) or Imagen, and save the image in its own output/images/ folder."
        )
    )
    parser.add_argument("request_json", type=Path, help="Path to image request JSON file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output image file path (overrides --output-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output folder (defaults to <json_dir>/output/images/).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help=(
            f"Override model_id (default: {DEFAULT_IMAGE_MODEL_ID}; "
            "also supports imagen-3.0-generate-002 / imagen-4.0-generate-001)."
        ),
    )
    parser.add_argument(
        "--aspect-ratio",
        default=None,
        help="Override aspect_ratio (1:1, 16:9, 9:16, 4:3, 3:4).",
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
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    json_dir = args.request_json.expanduser().resolve().parent

    api_key = resolve_gemini_api_key(args.api_key, json_dir=json_dir, script_dir=script_dir)
    if not api_key:
        print(
            "Error: Missing Google Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your environment/.env or pass --api-key YOUR_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        generate_and_download_image(
            args.request_json,
            api_key=api_key,
            base_url=args.base_url,
            model_id=args.model_id,
            aspect_ratio=args.aspect_ratio,
            output_path=args.output,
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
