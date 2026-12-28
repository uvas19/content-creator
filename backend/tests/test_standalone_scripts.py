"""End-to-end tests for standalone TTS, Veo/Gemini image, and Veo video scripts."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_script(filename: str):
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standalone_tts_veo_image_and_veo_video_scripts_in_same_directory(
    tmp_path: Path,
) -> None:
    tts_mod = _load_script("synthesize_tts.py")
    img_mod = _load_script("generate_veo_image.py")
    vid_mod = _load_script("generate_veo_video.py")

    captured_requests: list[dict[str, Any]] = []
    poll_counter = {"count": 0}

    class _MockMediaServerHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8")) if raw else {}
            captured_requests.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "xi_api_key": self.headers.get("xi-api-key"),
                    "goog_api_key": self.headers.get("x-goog-api-key"),
                    "json": body,
                }
            )

            # 1. ElevenLabs TTS
            if self.path.startswith("/v1/text-to-speech/"):
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("request-id", "el_standalone_tts_1")
                self.send_header("character-cost", "38")
                self.end_headers()
                self.wfile.write(b"ID3standalone-v4-tts-mp3")
                return

            # 2. Google Gemini Image (Nano Banana :generateContent)
            if self.path.endswith(":generateContent"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                img_b64 = base64.b64encode(b"\x89PNGfake-veo-image-bytes").decode("ascii")
                self.wfile.write(
                    json.dumps(
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "inlineData": {
                                                    "mimeType": "image/png",
                                                    "data": img_b64,
                                                }
                                            }
                                        ]
                                    }
                                }
                            ]
                        }
                    ).encode("utf-8")
                )
                return

            # 3. Google Imagen (:predict)
            if self.path.endswith(":predict"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                img_b64 = base64.b64encode(b"\x89PNGfake-imagen-bytes").decode("ascii")
                self.wfile.write(
                    json.dumps(
                        {
                            "predictions": [
                                {"bytesBase64Encoded": img_b64, "mimeType": "image/png"}
                            ]
                        }
                    ).encode("utf-8")
                )
                return

            # 4. Google Veo (:predictLongRunning)
            if self.path.endswith(":predictLongRunning"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"name": "models/veo-3.0-generate-001/operations/op-standalone-1"}).encode(
                        "utf-8"
                    )
                )
                return

            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            captured_requests.append(
                {
                    "method": "GET",
                    "path": self.path,
                    "goog_api_key": self.headers.get("x-goog-api-key"),
                }
            )
            if "/operations/op-standalone-1" in self.path:
                poll_counter["count"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if poll_counter["count"] < 2:
                    self.wfile.write(json.dumps({"name": "op-standalone-1", "done": False}).encode("utf-8"))
                else:
                    host, port = self.server.server_address
                    dl_uri = f"http://{host}:{port}/files/generated-veo.mp4"
                    self.wfile.write(
                        json.dumps(
                            {
                                "name": "op-standalone-1",
                                "done": True,
                                "response": {
                                    "generateVideoResponse": {
                                        "generatedSamples": [{"video": {"uri": dl_uri}}]
                                    }
                                },
                            }
                        ).encode("utf-8")
                    )
                return

            if self.path == "/files/generated-veo.mp4":
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.end_headers()
                self.wfile.write(b"\x00\x00\x00\x18ftypmp42-standalone-veo-video")
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockMediaServerHandler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        work_dir = tmp_path / "creator_outputs"
        work_dir.mkdir()

        # A. ElevenLabs v4 TTS script -> saves voiceover.mp3 in work_dir
        tts_json = work_dir / "voiceover.json"
        tts_json.write_text(
            json.dumps(
                {
                    "voice_id": "JBFqnCBsd6RMkjVDRZzb",
                    "model_id": "eleven_v4",
                    "language_code": "en",
                    "output_format": "mp3_44100_192",
                    "text": "[warm, measured] Welcome to our channel.",
                    "voice_settings": {
                        "stability": 0.5,
                        "similarity_boost": 0.8,
                        "style": 0.4,  # stripped automatically on eleven_v4
                    },
                }
            ),
            encoding="utf-8",
        )
        assert (
            tts_mod.main(
                [
                    str(tts_json),
                    "--api-key",
                    "el-test-key",
                    "--base-url",
                    base_url,
                ]
            )
            == 0
        )
        tts_out = work_dir / "output" / "tts" / "voiceover.mp3"
        assert tts_out.is_file()
        assert tts_out.read_bytes() == b"ID3standalone-v4-tts-mp3"
        assert captured_requests[-1]["path"] == "/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb?output_format=mp3_44100_192"
        assert captured_requests[-1]["json"]["voice_settings"] == {
            "stability": 0.5,
            "similarity_boost": 0.8,
        }

        # B. Veo / Gemini Image script -> saves output/images/keyframe.png
        img_json = work_dir / "keyframe.json"
        img_json.write_text(
            json.dumps(
                {
                    "model_id": "gemini-2.5-flash-image",
                    "prompt": "Sunlit studio desk overlooking mountains",
                    "aspect_ratio": "16:9",
                }
            ),
            encoding="utf-8",
        )
        assert (
            img_mod.main(
                [
                    str(img_json),
                    "--api-key",
                    "goog-test-key",
                    "--base-url",
                    base_url,
                ]
            )
            == 0
        )
        img_out = work_dir / "output" / "images" / "keyframe.png"
        assert img_out.is_file()
        assert img_out.read_bytes() == b"\x89PNGfake-veo-image-bytes"

        # Also verify Imagen model (:predict) support
        imagen_json = work_dir / "poster.json"
        imagen_json.write_text(
            json.dumps(
                {
                    "model_id": "imagen-3.0-generate-002",
                    "prompt": "Minimalist geometric poster",
                    "aspect_ratio": "1:1",
                }
            ),
            encoding="utf-8",
        )
        assert (
            img_mod.main(
                [
                    str(imagen_json),
                    "--api-key",
                    "goog-test-key",
                    "--base-url",
                    base_url,
                ]
            )
            == 0
        )
        assert (work_dir / "output" / "images" / "poster.png").read_bytes() == b"\x89PNGfake-imagen-bytes"

        # C. Veo Video script -> resolves "keyframe.png" from output/images/, polls operation, saves output/video/broll.mp4
        vid_json = work_dir / "broll.json"
        vid_json.write_text(
            json.dumps(
                {
                    "model_id": "veo-3.0-generate-001",
                    "prompt": "Slow dolly push-in across the desk",
                    "aspect_ratio": "16:9",
                    "duration_seconds": 8,
                    "reference_image_path": "keyframe.png",
                }
            ),
            encoding="utf-8",
        )
        assert (
            vid_mod.main(
                [
                    str(vid_json),
                    "--api-key",
                    "goog-test-key",
                    "--base-url",
                    base_url,
                    "--poll-interval",
                    "0",
                ]
            )
            == 0
        )
        vid_out = work_dir / "output" / "video" / "broll.mp4"
        assert vid_out.is_file()
        assert vid_out.read_bytes() == b"\x00\x00\x00\x18ftypmp42-standalone-veo-video"
        assert poll_counter["count"] == 2

        veo_start_req = next(
            r for r in captured_requests if r["path"].endswith(":predictLongRunning")
        )
        sent_img = veo_start_req["json"]["instances"][0]["image"]
        assert sent_img["mimeType"] == "image/png"
        assert base64.b64decode(sent_img["bytesBase64Encoded"]) == b"\x89PNGfake-veo-image-bytes"
    finally:
        server.shutdown()
        server.server_close()


def test_build_ssl_context_populates_ca_certs_when_default_store_empty(
    monkeypatch,
) -> None:
    import ssl

    for script_name in (
        "compose_music_from_plan.py",
        "synthesize_tts.py",
        "generate_veo_image.py",
        "generate_veo_video.py",
    ):
        mod = _load_script(script_name)

        # Simulate python.org macOS Python before `Install Certificates.command` (0 default CAs)
        def _empty_default_ctx(cafile: str | None = None) -> ssl.SSLContext:
            c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            if cafile:
                c.load_verify_locations(cafile=cafile)
            return c

        monkeypatch.setattr(mod.ssl, "create_default_context", _empty_default_ctx)
        ctx = mod.build_ssl_context()
        assert ctx.verify_mode == ssl.CERT_REQUIRED
        assert ctx.cert_store_stats()["x509_ca"] > 0

