#!/usr/bin/env python3
"""Standalone Python 3 script for ElevenLabs Text-to-Speech (Eleven v4 / v4 Turbo / Multilingual v2).

Zero external dependencies (uses Python standard library only). Reads a JSON request file,
resolves `voice_id` (from CLI `--voice-id`, JSON `voice_id`, or `ELEVENLABS_VOICE_ID_EN` /
`ELEVENLABS_VOICE_ID_HI` based on script language), calls `POST /v1/text-to-speech/{voice_id}`,
and saves the synthesized audio file in the same directory as the input JSON file.

Usage:
    export ELEVENLABS_API_KEY="your_api_key"
    python3 scripts/synthesize_tts.py scripts/sample_tts_request.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_TTS_MODEL_ID = "eleven_v4"
DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"
DEFAULT_VOICE_EN = "JBFqnCBsd6RMkjVDRZzb"  # George
DEFAULT_VOICE_HI = "EXAVITQu4vr4xnSDxMaL"  # Sarah (Multilingual)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LEGACY_NO_LANG_CODE_MODELS = {
    "eleven_multilingual_v2",
    "eleven_multilingual_v1",
    "eleven_monolingual_v1",
}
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
    """Read key=value entries from the first discovered .env files (earlier dirs win)."""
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
                cleaned_key = key.strip()
                cleaned_val = val.strip().strip("'").strip('"')
                if cleaned_key and cleaned_val:
                    merged[cleaned_key] = cleaned_val
        except OSError:
            continue
    return merged


def _search_dirs(json_dir: Path, script_dir: Path) -> list[Path]:
    cwd = Path.cwd()
    return [
        json_dir,
        cwd,
        cwd / "backend",
        script_dir,
        script_dir.parent,
        script_dir.parent / "backend",
    ]


def resolve_setting(name: str, explicit: str | None, dotenv_map: dict[str, str]) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    return dotenv_map.get(name)


def detect_language(text: str, explicit_lang: str | None = None) -> str:
    if explicit_lang and explicit_lang.strip():
        return explicit_lang.strip().lower()
    return "hi" if _DEVANAGARI_RE.search(text) else "en"


def build_tts_request(
    raw_data: Any,
    *,
    cli_voice_id: str | None = None,
    cli_model_id: str | None = None,
    cli_output_format: str | None = None,
    cli_seed: int | None = None,
    dotenv_map: dict[str, str] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Build `(voice_id, output_format, json_body)` for ElevenLabs `POST /v1/text-to-speech/{voice_id}`."""
    if not isinstance(raw_data, dict):
        raise ValueError("TTS input JSON must be a JSON object.")

    text = str(raw_data.get("text", "")).strip()
    if not text:
        raise ValueError("TTS JSON must include a non-empty 'text' string.")

    env_values = dotenv_map or {}
    model_id = str(cli_model_id or raw_data.get("model_id") or DEFAULT_TTS_MODEL_ID).strip()
    output_format = str(
        cli_output_format or raw_data.get("output_format") or DEFAULT_OUTPUT_FORMAT
    ).strip()

    raw_lang = raw_data.get("language_code")
    lang = detect_language(text, str(raw_lang) if raw_lang else None)

    voice_id = (cli_voice_id or raw_data.get("voice_id") or "").strip()
    if not voice_id:
        if lang.startswith("hi"):
            voice_id = (
                resolve_setting("ELEVENLABS_VOICE_ID_HI", None, env_values) or DEFAULT_VOICE_HI
            )
        else:
            voice_id = (
                resolve_setting("ELEVENLABS_VOICE_ID_EN", None, env_values) or DEFAULT_VOICE_EN
            )

    body: dict[str, Any] = {
        "text": text,
        "model_id": model_id,
    }

    is_v4 = model_id.lower().startswith("eleven_v4")
    supports_lang_code = model_id.lower() not in _LEGACY_NO_LANG_CODE_MODELS
    if raw_lang and supports_lang_code:
        body["language_code"] = str(raw_lang).strip()

    raw_vs = raw_data.get("voice_settings")
    if isinstance(raw_vs, dict) and raw_vs:
        if is_v4:
            # Eleven v4 / v4 Turbo accept stability, similarity_boost, and optional clone_strength
            v4_vs: dict[str, Any] = {}
            for k in ("stability", "similarity_boost", "clone_strength"):
                if k in raw_vs and raw_vs[k] is not None:
                    v4_vs[k] = raw_vs[k]
            if v4_vs:
                body["voice_settings"] = v4_vs
        else:
            body["voice_settings"] = {
                k: v for k, v in raw_vs.items() if k != "clone_strength" and v is not None
            }

    passthrough_fields = (
        "pronunciation_dictionary_locators",
        "seed",
        "previous_text",
        "next_text",
        "previous_request_ids",
        "next_request_ids",
        "use_pvc_as_ivc",
        "apply_text_normalization",
        "apply_language_text_normalization",
        "audio_effects",
    )
    for field in passthrough_fields:
        if field in raw_data and raw_data[field] is not None:
            body[field] = raw_data[field]

    if cli_seed is not None:
        body["seed"] = cli_seed

    return voice_id, output_format, body


def infer_extension(output_format: str, content_type: str = "") -> str:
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
    raw_body = ""
    try:
        raw_body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        pass
    lines = [f"ElevenLabs TTS API returned HTTP {exc.code} ({exc.reason})."]
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            lines.append(f"  Response: {json.dumps(parsed, indent=2)}")
        except json.JSONDecodeError:
            lines.append(f"  Response: {raw_body}")
    return "\n".join(lines)


def synthesize_and_download(
    request_file: Path,
    *,
    api_key: str | None,
    base_url: str = DEFAULT_BASE_URL,
    voice_id: str | None = None,
    model_id: str | None = None,
    output_format: str | None = None,
    output_path: Path | None = None,
    output_dir: Path | None = None,
    seed: int | None = None,
    dotenv_map: dict[str, str] | None = None,
    ca_bundle: Path | None = None,
    timeout_seconds: float = 180.0,
) -> Path:
    """Read `request_file`, call ElevenLabs TTS, and save audio under `output/tts/`."""
    resolved_json = request_file.expanduser().resolve()
    if not resolved_json.is_file():
        raise FileNotFoundError(f"TTS request JSON file not found: {resolved_json}")

    raw_data = json.loads(resolved_json.read_text(encoding="utf-8"))
    resolved_voice, resolved_fmt, payload = build_tts_request(
        raw_data,
        cli_voice_id=voice_id,
        cli_model_id=model_id,
        cli_output_format=output_format,
        cli_seed=seed,
        dotenv_map=dotenv_map,
    )

    query = urllib.parse.urlencode({"output_format": resolved_fmt})
    encoded_voice = urllib.parse.quote(resolved_voice, safe="")
    endpoint = f"{base_url.rstrip('/')}/v1/text-to-speech/{encoded_voice}?{query}"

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

    print(
        f"Synthesizing {len(payload['text'])} chars (voice_id={resolved_voice}, "
        f"model={payload['model_id']}, format={resolved_fmt}) ..."
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=ssl_ctx) as resp:
            content_type = resp.headers.get("Content-Type", "")
            request_id = resp.headers.get("request-id") or resp.headers.get("history-item-id")
            char_cost = resp.headers.get("character-cost")

            ext = infer_extension(resolved_fmt, content_type)
            if output_path is not None:
                target_path = output_path.expanduser().resolve()
            else:
                resolved_out_dir = (
                    output_dir.expanduser().resolve()
                    if output_dir is not None
                    else (resolved_json.parent / "output" / "tts")
                )
                target_path = resolved_out_dir / f"{resolved_json.stem}{ext}"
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

    meta = [f"{total_bytes:,} bytes"]
    if char_cost:
        meta.append(f"character-cost={char_cost}")
    if request_id:
        meta.append(f"request-id={request_id}")
    print(f"Saved voiceover audio to: {target_path} ({', '.join(meta)})")
    return target_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a JSON file containing ElevenLabs Text-to-Speech parameters, "
            "call the ElevenLabs TTS API, and save the audio in its own output/tts/ folder."
        )
    )
    parser.add_argument("request_json", type=Path, help="Path to TTS request JSON file.")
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
        help="Optional output folder (defaults to <json_dir>/output/tts/).",
    )
    parser.add_argument("--voice-id", default=None, help="Override ElevenLabs voice_id.")
    parser.add_argument(
        "--model-id",
        default=None,
        help=f"Override model_id (defaults to JSON model_id or {DEFAULT_TTS_MODEL_ID}).",
    )
    parser.add_argument(
        "--output-format",
        default=None,
        help=f"Override output_format (defaults to JSON output_format or {DEFAULT_OUTPUT_FORMAT}).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic seed.")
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
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    json_dir = args.request_json.expanduser().resolve().parent
    dotenv_map = _load_dotenv_values(_search_dirs(json_dir, script_dir))

    api_key = resolve_setting("ELEVENLABS_API_KEY", args.api_key, dotenv_map)
    is_direct = "api.elevenlabs.io" in args.base_url.lower()
    if is_direct and not api_key:
        print(
            "Error: Missing ElevenLabs API key. Set ELEVENLABS_API_KEY in your environment/.env "
            "or pass --api-key YOUR_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        synthesize_and_download(
            args.request_json,
            api_key=api_key,
            base_url=args.base_url,
            voice_id=args.voice_id,
            model_id=args.model_id,
            output_format=args.output_format,
            output_path=args.output,
            output_dir=args.output_dir,
            seed=args.seed,
            dotenv_map=dotenv_map,
            ca_bundle=args.ca_bundle,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
