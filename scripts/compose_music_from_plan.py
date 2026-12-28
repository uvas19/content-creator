#!/usr/bin/env python3
"""Standalone Python 3 script to compose music from a JSON composition plan via ElevenLabs Music API.

Zero external dependencies (uses Python standard library only). Reads a JSON file containing
`chunks` (either `{"composition_plan": {"chunks": [...]}}`, `{"chunks": [...]}`, or `[...]`),
calls `POST https://api.elevenlabs.io/v1/music`, and saves the generated audio file in the
same directory as the input JSON file.

Usage:
    export ELEVENLABS_API_KEY="your_api_key"
    python3 scripts/compose_music_from_plan.py scripts/sample_composition_plan.json
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_MODEL_ID = "music_v2_5"
DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"
MIN_CHUNK_MS = 3_000
MAX_CHUNK_MS = 120_000
MIN_TOTAL_MS = 3_000
MAX_TOTAL_MS = 600_000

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


def _load_api_key_from_dotenv(search_dirs: list[Path]) -> str | None:
    """Look for ELEVENLABS_API_KEY in nearby .env files if not set in os.environ."""
    for directory in search_dirs:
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
                if key.strip() == "ELEVENLABS_API_KEY":
                    cleaned = val.strip().strip("'").strip('"')
                    if cleaned:
                        return cleaned
        except OSError:
            continue
    return None


def resolve_api_key(explicit_key: str | None, json_dir: Path, script_dir: Path) -> str | None:
    """Resolve ElevenLabs API key from CLI flag, environment variable, or local .env file."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if env_key:
        return env_key
    cwd = Path.cwd()
    return _load_api_key_from_dotenv(
        [
            json_dir,
            cwd,
            cwd / "backend",
            script_dir,
            script_dir.parent,
            script_dir.parent / "backend",
        ]
    )


def build_compose_payload(
    raw_data: Any,
    *,
    cli_model_id: str | None = None,
    cli_seed: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Normalize input JSON into an exact ElevenLabs `POST /v1/music` request payload.

    Accepts any of:
      1. Full ElevenLabs compose payload: `{"model_id": "...", "composition_plan": {"chunks": [...]}}`
      2. Plan object: `{"chunks": [...], "seed": 42, ...}`
      3. Bare chunks array: `[{"text": "...", "duration_ms": 10000, "positive_styles": [...]}]`
    """
    top_options: dict[str, Any] = {}
    if isinstance(raw_data, list):
        chunks = raw_data
    elif isinstance(raw_data, dict):
        if isinstance(raw_data.get("composition_plan"), dict):
            plan_obj = raw_data["composition_plan"]
            chunks = plan_obj.get("chunks")
            top_options = {k: v for k, v in raw_data.items() if k != "composition_plan"}
        elif "chunks" in raw_data:
            chunks = raw_data.get("chunks")
            top_options = {k: v for k, v in raw_data.items() if k != "chunks"}
        else:
            raise ValueError(
                "Input JSON object must contain either 'composition_plan.chunks' or 'chunks'."
            )
    else:
        raise ValueError("Input JSON must be an object or an array of chunk objects.")

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("'chunks' must be a non-empty JSON array.")

    total_ms = 0
    for idx, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk #{idx} must be a JSON object.")
        # AudioRefChunk entries use `song_id` + `range`; GenerationChunkInput entries use `duration_ms`
        if "song_id" in chunk and isinstance(chunk.get("range"), dict):
            r = chunk["range"]
            dur = int(r.get("end_ms", 0)) - int(r.get("start_ms", 0))
        else:
            if not str(chunk.get("text", "")).strip():
                raise ValueError(f"Chunk #{idx} is missing a non-empty 'text' field.")
            if not isinstance(chunk.get("positive_styles"), list) or not chunk["positive_styles"]:
                raise ValueError(f"Chunk #{idx} must have a non-empty 'positive_styles' list.")
            dur = chunk.get("duration_ms")
            if not isinstance(dur, int) or not (MIN_CHUNK_MS <= dur <= MAX_CHUNK_MS):
                raise ValueError(
                    f"Chunk #{idx} 'duration_ms' ({dur!r}) must be an integer between "
                    f"{MIN_CHUNK_MS} and {MAX_CHUNK_MS} ms."
                )
        total_ms += dur

    if not (MIN_TOTAL_MS <= total_ms <= MAX_TOTAL_MS):
        raise ValueError(
            f"Total composition duration ({total_ms} ms) must be between "
            f"{MIN_TOTAL_MS} and {MAX_TOTAL_MS} ms."
        )

    payload: dict[str, Any] = {
        "composition_plan": {"chunks": chunks},
        "model_id": cli_model_id or top_options.get("model_id") or DEFAULT_MODEL_ID,
    }

    passthrough_keys = (
        "seed",
        "respect_sections_durations",
        "store_for_inpainting",
        "sign_with_c2pa",
        "finetune_id",
        "finetune_strength",
    )
    for key in passthrough_keys:
        if key in top_options and top_options[key] is not None:
            payload[key] = top_options[key]

    if cli_seed is not None:
        payload["seed"] = cli_seed

    return payload, total_ms


def infer_extension(output_format: str, content_type: str = "") -> str:
    """Determine output file extension from ElevenLabs `output_format` or HTTP `Content-Type`."""
    fmt = output_format.lower()
    ct = content_type.lower()
    if fmt.startswith("pcm_"):
        return ".pcm"
    if fmt.startswith("wav_") or "wav" in ct:
        return ".wav"
    if fmt.startswith("opus_") or "opus" in ct or "ogg" in ct:
        return ".opus"
    if fmt.startswith(("ulaw_", "alaw_")):
        return ".raw"
    return ".mp3"


def format_http_error(exc: urllib.error.HTTPError) -> str:
    """Extract a readable ElevenLabs error message (and policy suggestion if returned)."""
    raw_body = ""
    try:
        raw_body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        pass

    lines = [f"ElevenLabs API returned HTTP {exc.code} ({exc.reason})."]
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            detail = parsed.get("detail") if isinstance(parsed, dict) else None
            if isinstance(detail, dict):
                status = detail.get("status")
                message = detail.get("message")
                if status or message:
                    lines.append(f"  Detail: [{status or 'error'}] {message or ''}".rstrip())
                data = detail.get("data")
                if isinstance(data, dict):
                    if data.get("prompt_suggestion"):
                        lines.append(f"  Suggested prompt: {data['prompt_suggestion']}")
                    if data.get("composition_plan_suggestion"):
                        lines.append(
                            "  Suggested composition_plan:\n"
                            + json.dumps(data["composition_plan_suggestion"], indent=2)
                        )
            else:
                lines.append(f"  Response: {json.dumps(parsed, indent=2)}")
        except json.JSONDecodeError:
            lines.append(f"  Response: {raw_body}")
    return "\n".join(lines)


def compose_and_download(
    plan_file: Path,
    *,
    api_key: str | None,
    base_url: str = DEFAULT_BASE_URL,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    output_path: Path | None = None,
    output_dir: Path | None = None,
    model_id: str | None = None,
    seed: int | None = None,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 300.0,
) -> Path:
    """Read `plan_file`, call ElevenLabs `POST /v1/music`, and save audio under `output/music/`."""
    resolved_plan_path = plan_file.expanduser().resolve()
    if not resolved_plan_path.is_file():
        raise FileNotFoundError(f"Plan JSON file not found: {resolved_plan_path}")

    raw_data = json.loads(resolved_plan_path.read_text(encoding="utf-8"))
    payload, total_ms = build_compose_payload(
        raw_data,
        cli_model_id=model_id,
        cli_seed=seed,
    )

    query = urllib.parse.urlencode({"output_format": output_format})
    endpoint = f"{base_url.rstrip('/')}/v1/music?{query}"

    headers = {
        "Content-Type": "application/json",
        "Accept": "audio/*, application/octet-stream",
    }
    if api_key:
        headers["xi-api-key"] = api_key

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    ssl_ctx = build_ssl_context(ca_bundle)

    chunk_count = len(payload["composition_plan"]["chunks"])
    print(
        f"Composing {chunk_count} chunk(s) ({total_ms / 1000:.1f}s total, "
        f"model={payload['model_id']}, format={output_format}) via {base_url.rstrip('/')}/v1/music ..."
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            content_type = resp.headers.get("Content-Type", "")
            song_id = resp.headers.get("song-id")
            request_id = resp.headers.get("request-id")

            ext = infer_extension(output_format, content_type)
            if output_path is not None:
                target_path = output_path.expanduser().resolve()
            else:
                resolved_out_dir = (
                    output_dir.expanduser().resolve()
                    if output_dir is not None
                    else (resolved_plan_path.parent / "output" / "music")
                )
                target_path = resolved_out_dir / f"{resolved_plan_path.stem}{ext}"
            target_path.parent.mkdir(parents=True, exist_ok=True)

            total_bytes = 0
            with target_path.open("wb") as out_file:
                while True:
                    block = resp.read(65_536)
                    if not block:
                        break
                    out_file.write(block)
                    total_bytes += len(block)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(format_http_error(exc)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {endpoint}: {exc.reason}") from exc

    meta_parts = [f"{total_bytes:,} bytes"]
    if song_id:
        meta_parts.append(f"song-id={song_id}")
    if request_id:
        meta_parts.append(f"request-id={request_id}")
    print(f"Saved output audio to: {target_path} ({', '.join(meta_parts)})")
    return target_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a JSON file containing ElevenLabs Music composition chunks, "
            "call the ElevenLabs Music API, and save the audio file in its own output/music/ folder."
        )
    )
    parser.add_argument(
        "plan_json",
        type=Path,
        help="Path to JSON file containing composition chunks.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output audio file path (overrides --output-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output folder (defaults to <plan_json_dir>/output/music/).",
    )
    parser.add_argument(
        "--output-format",
        default=DEFAULT_OUTPUT_FORMAT,
        help=f"ElevenLabs output_format query parameter (default: {DEFAULT_OUTPUT_FORMAT}, e.g. mp3_48000_192).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help=f"Override model_id (defaults to JSON model_id or {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional integer seed overriding JSON seed for reproducible takes.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="ElevenLabs API key (defaults to ELEVENLABS_API_KEY env var or local .env).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ELEVENLABS_BASE_URL", DEFAULT_BASE_URL),
        help=(
            f"ElevenLabs API base URL (default: {DEFAULT_BASE_URL}; "
            "can also point to local proxy http://localhost:8000/api/v1/proxy/elevenlabs)."
        ),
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
        default=300.0,
        help="HTTP timeout in seconds (default: 300).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    plan_dir = args.plan_json.expanduser().resolve().parent

    api_key = resolve_api_key(args.api_key, json_dir=plan_dir, script_dir=script_dir)
    is_direct_elevenlabs = "api.elevenlabs.io" in args.base_url.lower()
    if is_direct_elevenlabs and not api_key:
        print(
            "Error: Missing ElevenLabs API key. Set ELEVENLABS_API_KEY in your environment/.env "
            "or pass --api-key YOUR_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        compose_and_download(
            args.plan_json,
            api_key=api_key,
            base_url=args.base_url,
            output_format=args.output_format,
            output_path=args.output,
            output_dir=args.output_dir,
            model_id=args.model_id,
            seed=args.seed,
            ca_bundle=args.ca_bundle,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
