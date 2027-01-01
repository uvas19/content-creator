"""End-to-end tests for standalone TTS, Veo/Gemini image, and Veo video scripts."""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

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
        "generate_image_series.py",
        "generate_video_series.py",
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


def test_generate_image_series_chains_previous_saved_image_across_n_steps(
    tmp_path: Path,
) -> None:
    series_mod = _load_script("generate_image_series.py")
    captured_calls: list[dict[str, Any]] = []
    call_idx = {"n": 0}

    class _MockSeriesGeminiHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            call_idx["n"] += 1
            step_number = call_idx["n"]
            captured_calls.append(
                {
                    "path": self.path,
                    "goog_api_key": self.headers.get("x-goog-api-key"),
                    "parts": body["contents"][0]["parts"],
                    "aspect_ratio": body["generationConfig"]["imageConfig"]["aspectRatio"],
                }
            )

            # Return distinct image bytes for each step so we can prove step K uses step (K-1)'s saved file
            distinct_png = f"\x89PNG-step-{step_number}-pixels".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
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
                                                "data": base64.b64encode(distinct_png).decode("ascii"),
                                            }
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockSeriesGeminiHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        work_dir = tmp_path / "series_workspace"
        work_dir.mkdir()
        series_json = work_dir / "four_step_story.json"
        prompts = [
            "Prompt 1: Empty sunlit studio desk",
            "Prompt 2: Add brass microphone and laptop on the desk",
            "Prompt 3: Shift window light to golden hour sunset",
            "Prompt 4: Night sky outside with warm desk lamp glowing",
        ]
        series_json.write_text(
            json.dumps(
                {
                    "series_name": "desk_progression",
                    "model_id": "gemini-2.5-flash-image",
                    "aspect_ratio": "16:9",
                    "prompts": prompts,
                }
            ),
            encoding="utf-8",
        )

        rc = series_mod.main(
            [
                str(series_json),
                "--api-key",
                "goog-series-key",
                "--base-url",
                base_url,
            ]
        )
        assert rc == 0
        assert len(captured_calls) == 4

        series_out_dir = work_dir / "output" / "image_series" / "desk_progression"
        step_files = [series_out_dir / f"step_0{i}.png" for i in range(1, 5)]
        for idx, path in enumerate(step_files, start=1):
            assert path.is_file()
            assert path.read_bytes() == f"\x89PNG-step-{idx}-pixels".encode("utf-8")

        # Step 1: NO reference image — only Prompt 1 text
        assert captured_calls[0]["parts"] == [{"text": prompts[0]}]

        # Steps 2, 3, 4: each uses the exact saved bytes from Step (i - 1) + Prompt i
        for i in range(1, 4):
            parts = captured_calls[i]["parts"]
            assert len(parts) == 2
            assert parts[0]["inlineData"]["mimeType"] == "image/png"
            decoded_ref = base64.b64decode(parts[0]["inlineData"]["data"])
            assert decoded_ref == f"\x89PNG-step-{i}-pixels".encode("utf-8")
            assert decoded_ref == step_files[i - 1].read_bytes()
            assert parts[1] == {"text": prompts[i]}

        # Verify manifest.json records the full reference chain
        manifest = json.loads((series_out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["total_images"] == 4
        assert manifest["steps"][0]["reference_image"] is None
        assert manifest["steps"][1]["reference_image"] == str(step_files[0])
        assert manifest["steps"][2]["reference_image"] == str(step_files[1])
        assert manifest["steps"][3]["reference_image"] == str(step_files[2])

        # Also verify direct one-shot CLI `--prompts` mode (without a JSON file)
        cli_out_dir = work_dir / "output" / "custom_cli_series"
        rc_cli = series_mod.main(
            [
                "--prompts",
                "CLI Prompt A",
                "CLI Prompt B",
                "--output-dir",
                str(cli_out_dir),
                "--api-key",
                "goog-series-key",
                "--base-url",
                base_url,
            ]
        )
        assert rc_cli == 0
        assert (cli_out_dir / "step_01.png").is_file()
        assert (cli_out_dir / "step_02.png").is_file()
        assert captured_calls[4]["parts"] == [{"text": "CLI Prompt A"}]
        assert base64.b64decode(captured_calls[5]["parts"][0]["inlineData"]["data"]) == (
            cli_out_dir / "step_01.png"
        ).read_bytes()
    finally:
        server.shutdown()
        server.server_close()


def test_generate_veo_video_supports_start_end_frames_duration_and_multi_clip_batches(
    tmp_path: Path,
) -> None:
    vid_mod = _load_script("generate_veo_video.py")
    assert (
        vid_mod.normalize_video_model_id(
            "veo-3.0-generate-001",
            base_url="https://generativelanguage.googleapis.com/v1beta",
        )
        == "gemini-omni-1.2-flash"
    )
    captured_starts: list[dict[str, Any]] = []
    op_counter = {"n": 0}

    class _MockOmniInterpolationHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            op_counter["n"] += 1
            op_id = f"v1_clip_{op_counter['n']}"
            captured_starts.append({"path": self.path, "body": body, "op_id": op_id})

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            # Exercise async polling on call #1 and synchronous completion on calls #2..#5
            if op_counter["n"] == 1:
                self.wfile.write(
                    json.dumps(
                        {"id": op_id, "object": "interaction", "status": "in_progress"}
                    ).encode("utf-8")
                )
                return

            mp4_b64 = base64.b64encode(f"MP4-DATA-{op_id}".encode("utf-8")).decode("ascii")
            self.wfile.write(
                json.dumps(
                    {
                        "id": op_id,
                        "object": "interaction",
                        "status": "completed",
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {"type": "video", "mime_type": "video/mp4", "data": mp4_b64}
                                ],
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        def do_GET(self) -> None:  # noqa: N802
            op_id = self.path.rsplit("/", 1)[-1]
            mp4_b64 = base64.b64encode(f"MP4-DATA-{op_id}".encode("utf-8")).decode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "id": op_id,
                        "object": "interaction",
                        "status": "completed",
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {"type": "video", "mime_type": "video/mp4", "data": mp4_b64}
                                ],
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockOmniInterpolationHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        work_dir = tmp_path / "veo_clips_workspace"
        series_frames_dir = work_dir / "output" / "image_series" / "desk_story"
        series_frames_dir.mkdir(parents=True)

        frame1 = series_frames_dir / "step_01.png"
        frame2 = series_frames_dir / "step_02.png"
        frame3 = series_frames_dir / "step_03.png"
        frame1.write_bytes(b"\x89PNG-FRAME-1")
        frame2.write_bytes(b"\x89PNG-FRAME-2")
        frame3.write_bytes(b"\x89PNG-FRAME-3")

        # 1. Direct CLI mode (no JSON file): start + end frame interpolation + duration + resolution
        cli_mp4 = work_dir / "output" / "video" / "interpolated_cli.mp4"
        rc_cli = vid_mod.main(
            [
                "--prompt",
                "Smooth camera push from morning desk to afternoon setup",
                "--start-image",
                str(frame1),
                "--end-image",
                str(frame2),
                "--duration",
                "8",
                "--resolution",
                "1080p",
                "-o",
                str(cli_mp4),
                "--api-key",
                "goog-veo-key",
                "--base-url",
                base_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc_cli == 0
        assert cli_mp4.read_bytes() == b"MP4-DATA-v1_clip_1"
        assert captured_starts[0]["path"] == "/interactions"

        first_call = captured_starts[0]["body"]
        assert first_call["model"] == "gemini-omni-1.2-flash"
        assert len(first_call["input"]) == 3
        assert first_call["input"][0]["type"] == "image"
        assert first_call["input"][0]["mime_type"] == "image/png"
        assert base64.b64decode(first_call["input"][0]["data"]) == b"\x89PNG-FRAME-1"
        assert first_call["input"][1]["type"] == "image"
        assert first_call["input"][1]["mime_type"] == "image/png"
        assert base64.b64decode(first_call["input"][1]["data"]) == b"\x89PNG-FRAME-2"
        assert first_call["input"][2] == {
            "type": "text",
            "text": "Smooth camera push from morning desk to afternoon setup",
        }
        assert first_call["response_format"] == {
            "type": "video",
            "aspect_ratio": "16:9",
            "duration": "8s",
            "resolution": "1080p",
        }
        assert first_call["generation_config"] == {
            "video_config": {"task": "image_to_video"}
        }

        # 2. Multi-clip batch JSON testing all frame combinations + durations (start+end, start-only, end-only, text-only)
        batch_json = work_dir / "storyboard_clips.json"
        batch_json.write_text(
            json.dumps(
                {
                    "series_name": "desk_transitions",
                    "aspect_ratio": "16:9",
                    "clips": [
                        {
                            "name": "both_frames",
                            "prompt": "Clip 1: interpolate frame 1 to frame 2",
                            "start_image_path": "desk_story/step_01.png",
                            "end_image_path": "desk_story/step_02.png",
                            "duration_seconds": 8,
                        },
                        {
                            "name": "start_only",
                            "prompt": "Clip 2: animate from frame 2",
                            "start_image_path": "desk_story/step_02.png",
                            "duration_seconds": 6,
                        },
                        {
                            "name": "end_only",
                            "prompt": "Clip 3: land on frame 3",
                            "end_image_path": "desk_story/step_03.png",
                            "duration_seconds": 4,
                        },
                        {
                            "name": "no_frames",
                            "prompt": "Clip 4: pure text-to-video b-roll",
                            "duration": 6,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        rc_batch = vid_mod.main(
            [
                str(batch_json),
                "--api-key",
                "goog-veo-key",
                "--base-url",
                base_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc_batch == 0
        assert len(captured_starts) == 5

        batch_out_dir = work_dir / "output" / "video" / "desk_transitions"
        assert (batch_out_dir / "clip_01_both_frames.mp4").read_bytes() == b"MP4-DATA-v1_clip_2"
        assert (batch_out_dir / "clip_02_start_only.mp4").read_bytes() == b"MP4-DATA-v1_clip_3"
        assert (batch_out_dir / "clip_03_end_only.mp4").read_bytes() == b"MP4-DATA-v1_clip_4"
        assert (batch_out_dir / "clip_04_no_frames.mp4").read_bytes() == b"MP4-DATA-v1_clip_5"

        # Clip 1: both start + end image items, duration 8s, task=image_to_video
        c1 = captured_starts[1]["body"]
        assert len(c1["input"]) == 3
        assert c1["response_format"]["duration"] == "8s"
        assert c1["generation_config"]["video_config"]["task"] == "image_to_video"

        # Clip 2: start image only, duration 6s, task=image_to_video
        c2 = captured_starts[2]["body"]
        assert len(c2["input"]) == 2
        assert base64.b64decode(c2["input"][0]["data"]) == b"\x89PNG-FRAME-2"
        assert c2["response_format"]["duration"] == "6s"
        assert c2["generation_config"]["video_config"]["task"] == "image_to_video"

        # Clip 3: end image only (reference image + landing prompt, no frame-0 image_to_video task), duration 4s
        c3 = captured_starts[3]["body"]
        assert len(c3["input"]) == 2
        assert base64.b64decode(c3["input"][0]["data"]) == b"\x89PNG-FRAME-3"
        assert "final frame lands seamlessly" in c3["input"][1]["text"]
        assert c3["response_format"]["duration"] == "4s"
        assert "generation_config" not in c3

        # Clip 4: text-only string input, duration 6s
        c4 = captured_starts[4]["body"]
        assert c4["input"] == "Clip 4: pure text-to-video b-roll"
        assert c4["response_format"]["duration"] == "6s"

        manifest = json.loads((batch_out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["total_clips"] == 4
        assert [c["duration_seconds"] for c in manifest["clips"]] == [8, 6, 4, 6]
    finally:
        server.shutdown()
        server.server_close()


def test_generate_video_series_single_command_modes_and_auto_frame_pairing(
    tmp_path: Path,
) -> None:
    series_vid_mod = _load_script("generate_video_series.py")
    captured_ops: dict[str, dict[str, Any]] = {}
    op_seq = {"n": 0}
    lock = threading.Lock()

    class _MockThreadedOmniHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                op_seq["n"] += 1
                op_id = f"v1_vseries_{op_seq['n']}"
                captured_ops[op_id] = body

            raw_input = body["input"]
            if isinstance(raw_input, list):
                prompt_text = next(item["text"] for item in raw_input if item["type"] == "text")
            else:
                prompt_text = str(raw_input)
            mp4_b64 = base64.b64encode(f"MP4[{prompt_text}]".encode("utf-8")).decode("ascii")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "id": op_id,
                        "object": "interaction",
                        "status": "completed",
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {"type": "video", "mime_type": "video/mp4", "data": mp4_b64}
                                ],
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockThreadedOmniHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        frames_dir = tmp_path / "frames_from_image_series"
        frames_dir.mkdir()
        for idx in range(1, 5):
            (frames_dir / f"step_0{idx}.png").write_bytes(f"\x89PNG-SERIES-F{idx}".encode("utf-8"))

        # 1. Single-command auto-pairing: 4 frames in --frames-dir + 3 --prompts + --durations + --concurrency 2
        auto_out_dir = tmp_path / "output" / "video_series" / "auto_paired"
        rc_auto = series_vid_mod.main(
            [
                "--series-name",
                "auto_paired",
                "--frames-dir",
                str(frames_dir),
                "--prompts",
                "Transition 1->2",
                "Transition 2->3",
                "Transition 3->4",
                "--durations",
                "8",
                "8",
                "8",
                "--concurrency",
                "2",
                "--output-dir",
                str(auto_out_dir),
                "--api-key",
                "goog-vseries-key",
                "--base-url",
                base_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc_auto == 0
        assert (auto_out_dir / "clip_01.mp4").read_bytes() == b"MP4[Transition 1->2]"
        assert (auto_out_dir / "clip_02.mp4").read_bytes() == b"MP4[Transition 2->3]"
        assert (auto_out_dir / "clip_03.mp4").read_bytes() == b"MP4[Transition 3->4]"

        # Verify concat_list.txt & manifest.json
        concat_txt = (auto_out_dir / "concat_list.txt").read_text(encoding="utf-8")
        assert concat_txt == "file 'clip_01.mp4'\nfile 'clip_02.mp4'\nfile 'clip_03.mp4'\n"

        manifest_auto = json.loads((auto_out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_auto["total_clips"] == 3
        assert manifest_auto["total_duration_seconds"] == 24
        # Verify consecutive (step_01->step_02), (step_02->step_03), (step_03->step_04) pairing
        assert manifest_auto["clips"][0]["start_image"].endswith("step_01.png")
        assert manifest_auto["clips"][0]["end_image"].endswith("step_02.png")
        assert manifest_auto["clips"][1]["start_image"].endswith("step_02.png")
        assert manifest_auto["clips"][1]["end_image"].endswith("step_03.png")
        assert manifest_auto["clips"][2]["start_image"].endswith("step_03.png")
        assert manifest_auto["clips"][2]["end_image"].endswith("step_04.png")

        # 2. Single-command explicit parallel CLI lists (--prompts + --start-images + --end-images with 'none' + --durations)
        explicit_out_dir = tmp_path / "output" / "video_series" / "explicit_cli"
        rc_explicit = series_vid_mod.main(
            [
                "--series-name",
                "explicit_cli",
                "--prompts",
                "Clip A both",
                "Clip B start-only",
                "Clip C text-only",
                "--start-images",
                str(frames_dir / "step_01.png"),
                str(frames_dir / "step_02.png"),
                "none",
                "--end-images",
                str(frames_dir / "step_02.png"),
                "none",
                "none",
                "--durations",
                "8",
                "6",
                "4",
                "--output-dir",
                str(explicit_out_dir),
                "--api-key",
                "goog-vseries-key",
                "--base-url",
                base_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc_explicit == 0
        manifest_exp = json.loads((explicit_out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert [c["mode"] for c in manifest_exp["clips"]] == [
            "start+end interpolation",
            "start-frame",
            "text-to-video",
        ]
        assert [c["duration_seconds"] for c in manifest_exp["clips"]] == [8, 6, 4]
    finally:
        server.shutdown()
        server.server_close()


def test_stitch_videos_plan_resolution_manifest_priority_and_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stitch_mod = _load_script("stitch_videos.py")

    # Verify sample_stitch_project.json is valid JSON with expected keys
    sample_cfg = json.loads((SCRIPTS_DIR / "sample_stitch_project.json").read_text(encoding="utf-8"))
    assert sample_cfg["clips_dir"] == "studio_day_to_night_video_series"
    assert sample_cfg["crossfade_seconds"] == 0.5

    series_dir = tmp_path / "output" / "video_series" / "custom_order_series"
    series_dir.mkdir(parents=True)
    clip_a = series_dir / "a_intro.mp4"
    clip_b = series_dir / "b_middle.mp4"
    clip_c = series_dir / "c_outro.mp4"
    stitched_existing = series_dir / "custom_order_series_stitched.mp4"
    for p in (clip_a, clip_b, clip_c, stitched_existing):
        p.write_bytes(b"placeholder-video-bytes")

    # Deliberately put c_outro first in manifest.json to verify manifest priority over alphabetical sort
    (series_dir / "manifest.json").write_text(
        json.dumps(
            {
                "clips": [
                    {"filename": "c_outro.mp4"},
                    {"filename": "a_intro.mp4"},
                    {"filename": "b_middle.mp4"},
                ]
            }
        ),
        encoding="utf-8",
    )

    discovered = stitch_mod.discover_clips_in_directory(series_dir)
    assert discovered == [clip_c.resolve(), clip_a.resolve(), clip_b.resolve()]

    # Verify dry-run CLI constructs xfade + amix(normalize=0) without writing output MP4
    music_file = tmp_path / "output" / "music" / "score.mp3"
    music_file.parent.mkdir(parents=True)
    music_file.write_bytes(b"placeholder-music")

    vo_file = tmp_path / "output" / "tts" / "narration.mp3"
    vo_file.parent.mkdir(parents=True)
    vo_file.write_bytes(b"placeholder-vo")

    rc = stitch_mod.main(
        [
            str(series_dir),
            "--crossfade",
            "0.5",
            "--transition",
            "dissolve",
            "--music",
            str(music_file),
            "--music-volume",
            "0.25",
            "--voiceover",
            str(vo_file),
            "--voiceover-delay",
            "0.4",
            "--dry-run",
        ]
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "xfade=transition=dissolve:duration=0.5000" in out_text
    assert "amix=inputs=2:duration=first:dropout_transition=0:normalize=0" in out_text
    assert "adelay=400:all=1" in out_text
    expected_out = tmp_path / "output" / "stitched" / "custom_order_series.mp4"
    assert str(expected_out) in out_text
    assert not expected_out.exists()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for end-to-end video stitching tests",
)
def test_stitch_videos_end_to_end_lossless_copy_and_crossfade_audio_mix(
    tmp_path: Path,
) -> None:
    stitch_mod = _load_script("stitch_videos.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    work_dir = tmp_path / "studio_workspace"
    series_dir = work_dir / "output" / "video_series" / "demo_reel"
    music_dir = work_dir / "output" / "music"
    tts_dir = work_dir / "output" / "tts"
    series_dir.mkdir(parents=True)
    music_dir.mkdir(parents=True)
    tts_dir.mkdir(parents=True)

    # Generate 3 synthetic 2.0s H.264 320x180 video-only MP4 clips (matching typical Veo silent clips)
    colors = ("red", "green", "blue")
    silent_clips: list[Path] = []
    for idx, color in enumerate(colors, start=1):
        clip_path = series_dir / f"clip_0{idx}.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=320x180:r=24:d=2.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(clip_path),
            ],
            check=True,
            capture_output=True,
        )
        silent_clips.append(clip_path)

    (series_dir / "concat_list.txt").write_text(
        "".join(f"file '{p.name}'\n" for p in silent_clips),
        encoding="utf-8",
    )

    # 1. Lossless auto-mode (stream copy) folder stitch -> <work_dir>/output/stitched/demo_reel.mp4 (~6.0s)
    rc_copy = stitch_mod.main([str(series_dir)])
    assert rc_copy == 0

    stitched_copy_mp4 = work_dir / "output" / "stitched" / "demo_reel.mp4"
    stitched_copy_manifest = work_dir / "output" / "stitched" / "demo_reel.manifest.json"
    assert stitched_copy_mp4.is_file()
    assert stitched_copy_manifest.is_file()

    copy_meta = json.loads(stitched_copy_manifest.read_text(encoding="utf-8"))
    assert copy_meta["resolved_mode"] == "copy"
    assert copy_meta["total_clips"] == 3

    probed_copy = stitch_mod.probe_clip(stitched_copy_mp4, ffprobe_bin=ffprobe_bin)
    assert probed_copy.duration == pytest.approx(6.0, abs=0.25)
    assert probed_copy.width == 320
    assert probed_copy.height == 180
    assert probed_copy.video_codec == "h264"
    assert probed_copy.has_audio is False

    # 2. Crossfade (0.5s x 2 = 1.0s overlap -> ~5.0s total) + looped background music + voiceover + mixed clip audio
    #    Replace clip_02 with a clip that HAS an embedded audio tone to verify mixed silent/audio clip handling!
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=yellow:s=320x180:r=24:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(silent_clips[1]),
        ],
        check=True,
        capture_output=True,
    )

    bg_music = music_dir / "ambient_loop.mp3"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=1.5",
            str(bg_music),
        ],
        check=True,
        capture_output=True,
    )

    voiceover = tts_dir / "intro_vo.mp3"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.5",
            str(voiceover),
        ],
        check=True,
        capture_output=True,
    )

    project_json = work_dir / "stitch_reel.json"
    project_json.write_text(
        json.dumps(
            {
                "output_name": "demo_reel_final",
                "clips_dir": "demo_reel",
                "mode": "auto",
                "crossfade_seconds": 0.5,
                "transition": "fade",
                "keep_clip_audio": True,
                "clip_audio_volume": 0.5,
                "voiceover_path": "intro_vo.mp3",
                "voiceover_volume": 1.0,
                "voiceover_delay_seconds": 0.25,
                "music_path": "ambient_loop.mp3",
                "music_volume": 0.2,
                "loop_music": True,
                "music_fade_out_seconds": 1.0,
            }
        ),
        encoding="utf-8",
    )

    rc_mix = stitch_mod.main([str(project_json), "--preset", "ultrafast"])
    assert rc_mix == 0

    final_mp4 = work_dir / "output" / "stitched" / "demo_reel_final.mp4"
    final_manifest = work_dir / "output" / "stitched" / "demo_reel_final.manifest.json"
    assert final_mp4.is_file()
    assert final_manifest.is_file()

    mix_meta = json.loads(final_manifest.read_text(encoding="utf-8"))
    assert mix_meta["resolved_mode"] == "reencode"
    assert mix_meta["crossfade_seconds"] == 0.5
    assert mix_meta["total_duration_seconds"] == pytest.approx(5.0, abs=0.05)

    probed_final = stitch_mod.probe_clip(final_mp4, ffprobe_bin=ffprobe_bin)
    assert probed_final.duration == pytest.approx(5.0, abs=0.25)
    assert probed_final.width == 320
    assert probed_final.height == 180
    assert probed_final.video_codec == "h264"
    assert probed_final.has_audio is True


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for sequential last-frame extraction tests",
)
def test_generate_video_series_chains_extracted_last_frame_into_next_clip(
    tmp_path: Path,
) -> None:
    series_vid_mod = _load_script("generate_video_series.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None

    # Validate sample_chained_video_series.json parses cleanly with chain_last_frame=True
    sample_chained = json.loads(
        (SCRIPTS_DIR / "sample_chained_video_series.json").read_text(encoding="utf-8")
    )
    parsed_name, parsed_specs = series_vid_mod.parse_video_series_definition(
        sample_chained,
        base_dir=SCRIPTS_DIR,
        default_series_name="sample",
    )
    assert parsed_name == "continuous_atrium_walkthrough"
    assert [s.chain_from_previous for s in parsed_specs] == [False, True, True]

    # Build 3 synthetic two-tone MP4 clips where each clip's FIRST half and LAST half have distinct RGB colors:
    #   Clip 1: red      -> blue      (so extracted final frame MUST be blue, not red!)
    #   Clip 2: blue     -> 0x00FF00  (so extracted final frame MUST be bright green, not blue!)
    #   Clip 3: 0x00FF00 -> yellow
    clip_bytes_by_idx: dict[int, bytes] = {}
    color_pairs = [(1, "red", "blue"), (2, "blue", "0x00FF00"), (3, "0x00FF00", "yellow")]
    for idx, first_c, last_c in color_pairs:
        tmp_mp4 = tmp_path / f"synth_clip_{idx}.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={first_c}:s=64x64:r=4:d=0.5",
                "-f",
                "lavfi",
                "-i",
                f"color=c={last_c}:s=64x64:r=4:d=0.5",
                "-filter_complex",
                "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                str(tmp_mp4),
            ],
            check=True,
        )
        clip_bytes_by_idx[idx] = tmp_mp4.read_bytes()

    captured_veo_starts: list[dict[str, Any]] = []
    op_counter = {"n": 0}

    class _MockChainedOmniHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            op_counter["n"] += 1
            clip_num = op_counter["n"]
            op_id = f"v1_chained_{clip_num}"
            captured_veo_starts.append({"clip_num": clip_num, "body": body})
            mp4_b64 = base64.b64encode(clip_bytes_by_idx[clip_num]).decode("ascii")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "id": op_id,
                        "object": "interaction",
                        "status": "completed",
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {"type": "video", "mime_type": "video/mp4", "data": mp4_b64}
                                ],
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockChainedOmniHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        hero_start = tmp_path / "initial_hero.png"
        hero_start.write_bytes(b"\x89PNG-INITIAL-HERO")
        target_finale = tmp_path / "finale_target.png"
        target_finale.write_bytes(b"\x89PNG-FINALE-TARGET")

        out_dir = tmp_path / "output" / "video_series" / "chained_story"
        rc = series_vid_mod.main(
            [
                "--series-name",
                "chained_story",
                "--chain-last-frame",
                "--initial-image",
                str(hero_start),
                "--prompts",
                "Shot 1: Red morphs into blue",
                "Shot 2: Continue from blue into green",
                "Shot 3: Continue from green to target finale",
                "--end-images",
                "none",
                "none",
                str(target_finale),
                "--durations",
                "6",
                "6",
                "8",
                "--concurrency",
                "4",  # must automatically downgrade to sequential concurrency=1
                "--stitch",
                "--output-dir",
                str(out_dir),
                "--api-key",
                "goog-chain-key",
                "--base-url",
                base_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc == 0
        assert len(captured_veo_starts) == 3

        extracted_1 = out_dir / "extracted_frames" / "clip_01_last_frame.png"
        extracted_2 = out_dir / "extracted_frames" / "clip_02_last_frame.png"
        assert extracted_1.is_file()
        assert extracted_2.is_file()

        # Verify extracted_1 pixel is BLUE (dominant B > 200, R < 30), proving we extracted the LAST frame of Clip 1!
        rgb_1 = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", str(extracted_1), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        assert rgb_1[0] < 30 and rgb_1[2] > 200

        # Verify extracted_2 pixel is GREEN (dominant G > 200, B < 30), proving we extracted the LAST frame of Clip 2!
        rgb_2 = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", str(extracted_2), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        assert rgb_2[1] > 200 and rgb_2[2] < 30

        # Clip 1 used --initial-image and no end frame (1 image + 1 text in Omni input)
        body_1 = captured_veo_starts[0]["body"]
        assert body_1["model"] == "gemini-omni-1.2-flash"
        assert len(body_1["input"]) == 2
        assert base64.b64decode(body_1["input"][0]["data"]) == b"\x89PNG-INITIAL-HERO"
        assert body_1["generation_config"]["video_config"]["task"] == "image_to_video"

        # Clip 2 received exact PNG bytes of Clip 1's extracted final frame as its starting image
        body_2 = captured_veo_starts[1]["body"]
        assert len(body_2["input"]) == 2
        assert base64.b64decode(body_2["input"][0]["data"]) == extracted_1.read_bytes()
        assert body_2["input"][0]["mime_type"] == "image/png"
        assert body_2["generation_config"]["video_config"]["task"] == "image_to_video"

        # Clip 3 received exact PNG bytes of Clip 2's extracted final frame AND its explicit target end frame!
        body_3 = captured_veo_starts[2]["body"]
        assert len(body_3["input"]) == 3
        assert base64.b64decode(body_3["input"][0]["data"]) == extracted_2.read_bytes()
        assert base64.b64decode(body_3["input"][1]["data"]) == b"\x89PNG-FINALE-TARGET"
        assert body_3["generation_config"]["video_config"]["task"] == "image_to_video"

        # Verify manifest.json records full extraction & chaining lineage + stitched master MP4
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["chain_last_frame"] is True
        assert [c["chained_from_previous_clip"] for c in manifest["clips"]] == [False, True, True]
        assert manifest["clips"][0]["extracted_last_frame"] == str(extracted_1)
        assert manifest["clips"][1]["extracted_last_frame"] == str(extracted_2)
        assert manifest["clips"][2]["extracted_last_frame"] is None
        assert manifest["clips"][1]["start_image"] == str(extracted_1)
        assert manifest["clips"][2]["start_image"] == str(extracted_2)
        assert (out_dir / "chained_story_stitched.mp4").is_file()
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for mixed start/end + chaining tests",
)
def test_generate_video_series_flexible_optional_start_and_end_frame_overrides(
    tmp_path: Path,
) -> None:
    series_vid_mod = _load_script("generate_video_series.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None

    # 1. Verify unit parsing of JSON + CLI sparse 'INDEX=PATH' overrides + 'no_chain' opt-out
    json_cfg = {
        "series_name": "mixed_anchors",
        "chain_last_frame": True,
        "clips": [
            {"prompt": "Clip 1"},
            {"prompt": "Clip 2"},
            {"prompt": "Clip 3"},
            {"prompt": "Clip 4", "use_previous_last_frame": False},
        ],
    }
    _, specs = series_vid_mod.parse_video_series_definition(
        json_cfg,
        base_dir=tmp_path,
        default_series_name="fallback",
        cli_initial_image="open.png",
        cli_final_image="close.png",
        cli_start_images=["3=cutaway.png"],
        cli_end_images=["1=anchor1.png"],
    )
    # Clip 1: start=open.png, end=anchor1.png, chain=False
    assert (specs[0].start_image_raw, specs[0].end_image_raw, specs[0].chain_from_previous) == (
        "open.png",
        "anchor1.png",
        False,
    )
    # Clip 2: start=None (chains from Clip 1's last frame!), end=None, chain=True
    assert (specs[1].start_image_raw, specs[1].end_image_raw, specs[1].chain_from_previous) == (
        None,
        None,
        True,
    )
    # Clip 3: explicit start=cutaway.png overrides chain -> chain=False!
    assert (specs[2].start_image_raw, specs[2].end_image_raw, specs[2].chain_from_previous) == (
        "cutaway.png",
        None,
        False,
    )
    # Clip 4: use_previous_last_frame=False opts out of start frame, end=close.png (end-frame only!)
    assert (specs[3].start_image_raw, specs[3].end_image_raw, specs[3].chain_from_previous) == (
        None,
        "close.png",
        False,
    )

    # Also verify 'no_chain' token via CLI --start-images
    _, specs_no_chain = series_vid_mod.parse_video_series_definition(
        {"chain_last_frame": True, "prompts": ["P1", "P2", "P3"]},
        base_dir=tmp_path,
        default_series_name="nc",
        cli_start_images=["2=no_chain"],
    )
    assert [s.chain_from_previous for s in specs_no_chain] == [False, False, True]

    # 2. End-to-end execution of a 4-clip hybrid series (JSON file + CLI sparse overrides):
    #    - Clip 1: start=opening.png, end=beat1_end.png
    #    - Clip 2: chained start from Clip 1's last frame, no end
    #    - Clip 3: explicit start=scene_cut.png (overrides chaining), no end
    #    - Clip 4: resumes chaining from Clip 3's last frame + end=finale.png
    synth_mp4 = tmp_path / "tiny_clip.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x2266CC:s=64x64:r=4:d=0.5",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            str(synth_mp4),
        ],
        check=True,
    )
    mp4_b64 = base64.b64encode(synth_mp4.read_bytes()).decode("ascii")

    captured_bodies: list[dict[str, Any]] = []
    seq = {"n": 0}

    class _MockHybridHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seq["n"] += 1
            captured_bodies.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "id": f"v1_hyb_{seq['n']}",
                        "object": "interaction",
                        "status": "completed",
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {"type": "video", "mime_type": "video/mp4", "data": mp4_b64}
                                ],
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockHybridHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        opening = tmp_path / "opening.png"
        beat1_end = tmp_path / "beat1_end.png"
        scene_cut = tmp_path / "scene_cut.png"
        finale = tmp_path / "finale.png"
        opening.write_bytes(b"\x89PNG-OPENING")
        beat1_end.write_bytes(b"\x89PNG-BEAT1-END")
        scene_cut.write_bytes(b"\x89PNG-SCENE-CUT")
        finale.write_bytes(b"\x89PNG-FINALE")

        hybrid_json = tmp_path / "hybrid_series.json"
        hybrid_json.write_text(
            json.dumps(
                {
                    "series_name": "hybrid_run",
                    "chain_last_frame": True,
                    "clips": [
                        {"prompt": "Clip 1 opening to beat 1"},
                        {"prompt": "Clip 2 chained continuation"},
                        {"prompt": "Clip 3 cutaway scene"},
                        {"prompt": "Clip 4 resume chain into finale"},
                    ],
                }
            ),
            encoding="utf-8",
        )

        rc = series_vid_mod.main(
            [
                str(hybrid_json),
                "--start-image",
                str(opening),
                "--end-image",
                str(finale),
                "--start-images",
                f"3={scene_cut}",
                "--end-images",
                f"1={beat1_end}",
                "--api-key",
                "goog-hybrid-key",
                "--base-url",
                base_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc == 0
        assert len(captured_bodies) == 4

        out_dir = tmp_path / "output" / "video_series" / "hybrid_run"
        ext_1 = out_dir / "extracted_frames" / "clip_01_last_frame.png"
        ext_2 = out_dir / "extracted_frames" / "clip_02_last_frame.png"
        ext_3 = out_dir / "extracted_frames" / "clip_03_last_frame.png"

        # Clip 1's last frame was extracted (needed by Clip 2), Clip 2's was NOT (Clip 3 had explicit start),
        # and Clip 3's WAS extracted (needed by Clip 4)!
        assert ext_1.is_file()
        assert not ext_2.exists()
        assert ext_3.is_file()

        # Clip 1: start=opening.png, end=beat1_end.png -> 2 image items + 1 text item
        assert len(captured_bodies[0]["input"]) == 3
        assert base64.b64decode(captured_bodies[0]["input"][0]["data"]) == b"\x89PNG-OPENING"
        assert base64.b64decode(captured_bodies[0]["input"][1]["data"]) == b"\x89PNG-BEAT1-END"

        # Clip 2: start=clip_01_last_frame.png, no end frame -> 1 image item + 1 text item
        assert len(captured_bodies[1]["input"]) == 2
        assert base64.b64decode(captured_bodies[1]["input"][0]["data"]) == ext_1.read_bytes()

        # Clip 3: start=scene_cut.png, no end frame -> 1 image item + 1 text item
        assert len(captured_bodies[2]["input"]) == 2
        assert base64.b64decode(captured_bodies[2]["input"][0]["data"]) == b"\x89PNG-SCENE-CUT"

        # Clip 4: start=clip_03_last_frame.png, end=finale.png -> 2 image items + 1 text item
        assert len(captured_bodies[3]["input"]) == 3
        assert base64.b64decode(captured_bodies[3]["input"][0]["data"]) == ext_3.read_bytes()
        assert base64.b64decode(captured_bodies[3]["input"][1]["data"]) == b"\x89PNG-FINALE"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for end-to-end produce_video.py tests",
)
def test_produce_video_end_to_end_pipeline_image_wiring_audio_mix_and_resume(
    tmp_path: Path,
) -> None:
    prod_mod = _load_script("produce_video.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    # 1. Validate --dry-run planning & @image:* validation errors before network execution
    with pytest.raises(ValueError, match="unknown generated image '@image:missing'"):
        prod_mod.build_production_plan(
            {
                "production_name": "bad_ref",
                "images": {"steps": [{"id": "hero", "prompt": "Hero desk"}]},
                "videos": {
                    "clips": [
                        {"prompt": "Pan across desk", "start_image": "@image:missing"}
                    ]
                },
            },
            base_dir=tmp_path,
            default_name="bad_ref",
        )

    # Synthesize real tiny MP3 audio, PNG image, and 1.2s H.264 MP4 fixtures for realistic ffmpeg muxing
    vo_fixture = tmp_path / "fixture_vo.mp3"
    music_fixture = tmp_path / "fixture_music.mp3"
    clip_fixture = tmp_path / "fixture_clip.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:a",
            "libmp3lame",
            str(vo_fixture),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=2.0",
            "-c:a",
            "libmp3lame",
            str(music_fixture),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1E55AA:s=128x72:r=12:d=1.2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            str(clip_fixture),
        ],
        check=True,
    )
    vo_bytes = vo_fixture.read_bytes()
    music_bytes = music_fixture.read_bytes()
    clip_b64 = base64.b64encode(clip_fixture.read_bytes()).decode("ascii")

    counters = {"tts": 0, "music": 0, "images": 0, "videos": 0}
    captured_music_payloads: list[dict[str, Any]] = []
    captured_image_payloads: list[dict[str, Any]] = []
    captured_video_payloads: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _MockUnifiedProvidersHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            if "/v1/text-to-speech/" in self.path:
                with lock:
                    counters["tts"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.end_headers()
                self.wfile.write(vo_bytes)
                return

            if self.path.startswith("/v1/music"):
                with lock:
                    counters["music"] += 1
                    captured_music_payloads.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.end_headers()
                self.wfile.write(music_bytes)
                return

            if ":generateContent" in self.path:
                with lock:
                    counters["images"] += 1
                    idx = counters["images"]
                    captured_image_payloads.append(body)
                img_b64 = base64.b64encode(b"\x89PNG-PROD-IMG-" + str(idx).encode("ascii")).decode("ascii")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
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

            if self.path == "/interactions":
                with lock:
                    counters["videos"] += 1
                    v_idx = counters["videos"]
                    captured_video_payloads.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "id": f"v1_prod_clip_{v_idx}",
                            "object": "interaction",
                            "status": "completed",
                            "steps": [
                                {
                                    "type": "model_output",
                                    "content": [
                                        {
                                            "type": "video",
                                            "mime_type": "video/mp4",
                                            "data": clip_b64,
                                        }
                                    ],
                                }
                            ],
                        }
                    ).encode("utf-8")
                )
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockUnifiedProvidersHandler)
    mock_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        prod_spec = {
            "production_name": "full_demo_reel",
            "aspect_ratio": "16:9",
            "tts": {
                "enabled": True,
                "model_id": "eleven_v4",
                "language_code": "en",
                "text": "[warm] Welcome to the unified video production pipeline.",
            },
            "music": {
                "enabled": True,
                "prompt": "Gentle ambient underscore",
                "force_instrumental": True,
            },
            "images": {
                "enabled": True,
                "mode": "chained_series",
                "steps": [
                    {"id": "morning", "prompt": "Morning oak desk"},
                    {"id": "setup", "prompt": "Afternoon laptop setup"},
                    {"id": "night", "prompt": "Glowing midnight studio"},
                ],
            },
            "videos": {
                "model_id": "gemini-omni-1.2-flash",
                "clips": [
                    {
                        "name": "shot_1",
                        "prompt": "Morning to afternoon dolly",
                        "start_image": "@image:morning",
                        "end_image": "@image:setup",
                        "duration_seconds": 4,
                    },
                    {
                        "name": "shot_2",
                        "prompt": "Afternoon to night transition",
                        "start_image": "@image:setup",
                        "end_image": "@image:night",
                        "duration_seconds": 4,
                    },
                ],
            },
            "stitch": {
                "enabled": True,
                "crossfade_seconds": 0.3,
                "transition": "fade",
                "voiceover_volume": 1.0,
                "music_volume": 0.25,
            },
        }
        prod_json = tmp_path / "demo_production.json"
        prod_json.write_text(json.dumps(prod_spec, indent=2), encoding="utf-8")

        rc = prod_mod.main(
            [
                str(prod_json),
                "--elevenlabs-api-key",
                "xi-test",
                "--gemini-api-key",
                "goog-test",
                "--elevenlabs-base-url",
                mock_url,
                "--gemini-base-url",
                mock_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc == 0
        assert counters == {"tts": 1, "music": 1, "images": 3, "videos": 2}

        # Verify music_length_ms was auto-computed from expected timeline (4s + 4s - 0.3s = 7.7s -> 7700ms)
        assert captured_music_payloads[0]["music_length_ms"] == 7700

        # Verify chained image series passed step 1 into step 2, and step 2 into step 3
        assert len(captured_image_payloads[0]["contents"][0]["parts"]) == 1
        assert (
            base64.b64decode(
                captured_image_payloads[1]["contents"][0]["parts"][0]["inlineData"]["data"]
            )
            == b"\x89PNG-PROD-IMG-1"
        )
        assert (
            base64.b64decode(
                captured_image_payloads[2]["contents"][0]["parts"][0]["inlineData"]["data"]
            )
            == b"\x89PNG-PROD-IMG-2"
        )

        # Verify @image:morning -> @image:setup and @image:setup -> @image:night wired into video clips
        by_prompt = {
            next(it["text"] for it in p["input"] if it["type"] == "text"): p
            for p in captured_video_payloads
        }
        shot1_in = by_prompt["Morning to afternoon dolly"]["input"]
        shot2_in = by_prompt["Afternoon to night transition"]["input"]
        assert base64.b64decode(shot1_in[0]["data"]) == b"\x89PNG-PROD-IMG-1"
        assert base64.b64decode(shot1_in[1]["data"]) == b"\x89PNG-PROD-IMG-2"
        assert base64.b64decode(shot2_in[0]["data"]) == b"\x89PNG-PROD-IMG-2"
        assert base64.b64decode(shot2_in[1]["data"]) == b"\x89PNG-PROD-IMG-3"

        prod_dir = tmp_path / "output" / "productions" / "full_demo_reel"
        final_mp4 = prod_dir / "full_demo_reel_final.mp4"
        manifest_file = prod_dir / "production_manifest.json"
        assert final_mp4.is_file()
        assert manifest_file.is_file()

        probe_out = json.loads(
            subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "json",
                    str(final_mp4),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        stream_types = {s["codec_type"] for s in probe_out["streams"]}
        assert stream_types == {"video", "audio"}

        # 2. Tweak ONLY stitch.crossfade_seconds (0.3 -> 0.0) with explicit music.duration_ms=7700 and re-run --resume:
        #    Must make ZERO new TTS, Music, Images, or Videos API calls!
        prod_spec["music"]["duration_ms"] = 7700
        prod_spec["stitch"]["crossfade_seconds"] = 0.0
        prod_json.write_text(json.dumps(prod_spec, indent=2), encoding="utf-8")

        rc_resume = prod_mod.main(
            [
                str(prod_json),
                "--resume",
                "--elevenlabs-api-key",
                "xi-test",
                "--gemini-api-key",
                "goog-test",
                "--elevenlabs-base-url",
                mock_url,
                "--gemini-base-url",
                mock_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc_resume == 0
        assert counters == {"tts": 1, "music": 1, "images": 3, "videos": 2}

        # 3. Tweak ONLY per-clip playback speeds (2.0x on clip 1, 0.5x on clip 2) and re-run --resume:
        #    Must reuse raw Gemini Omni clips (ZERO new /interactions calls!) while re-timing in stitch!
        prod_spec["videos"]["clips"][0]["speed"] = 2.0
        prod_spec["videos"]["clips"][1]["speed"] = 0.5
        prod_json.write_text(json.dumps(prod_spec, indent=2), encoding="utf-8")

        rc_speed_resume = prod_mod.main(
            [
                str(prod_json),
                "--resume",
                "--elevenlabs-api-key",
                "xi-test",
                "--gemini-api-key",
                "goog-test",
                "--elevenlabs-base-url",
                mock_url,
                "--gemini-base-url",
                mock_url,
                "--poll-interval",
                "0",
            ]
        )
        assert rc_speed_resume == 0
        assert counters == {"tts": 1, "music": 1, "images": 3, "videos": 2}

        # Fixture clips are 1.2s each -> 1.2/2.0 (0.6s) + 1.2/0.5 (2.4s) = 3.0s stitched duration
        retimed_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert retimed_manifest["stages"]["stitch"]["total_duration_seconds"] == pytest.approx(
            3.0, abs=0.2
        )
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for per-clip speed re-timing tests",
)
def test_stitch_videos_and_produce_video_per_clip_speed_and_smooth_slowmo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stitch_mod = _load_script("stitch_videos.py")
    prod_mod = _load_script("produce_video.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    # 1. Unit checks for pitch-preserving atempo chain decomposition and sparse speed parsing
    assert stitch_mod.build_atempo_filter_chain(1.0) == ""
    assert stitch_mod.build_atempo_filter_chain(1.5) == "atempo=1.5000"
    assert stitch_mod.build_atempo_filter_chain(0.25) == "atempo=0.5000,atempo=0.5000"
    assert stitch_mod.resolve_per_clip_speeds(
        count=3,
        config_default_speed=1.0,
        cli_speeds=["2=0.5x", "3=2.0"],
    ) == [1.0, 0.5, 2.0]

    # 2. Verify produce_video.build_production_plan adjusts expected_timeline_seconds & auto music duration_ms
    plan = prod_mod.build_production_plan(
        {
            "production_name": "speed_plan_check",
            "music": {"prompt": "Ambient synth pulse"},
            "videos": {
                "clips": [
                    {"prompt": "Fast intro", "duration_seconds": 8, "speed": 2.0},  # 4.0s
                    {"prompt": "Slow hero", "duration_seconds": 8, "speed": 0.5},   # 16.0s
                ]
            },
            "stitch": {"crossfade_seconds": 0.5, "smooth_slowmo": True},
        },
        base_dir=tmp_path,
        default_name="speed_plan_check",
    )
    assert plan.expected_timeline_seconds == pytest.approx(19.5)
    assert plan.music_config is not None
    assert plan.music_config["duration_ms"] == 19500

    # 3. End-to-end real ffmpeg stitch with per-clip speeds + embedded audio + crossfade:
    #    Clip 1: 2.0s @ 2.0x -> 1.0s
    #    Clip 2: 2.0s @ 0.5x -> 4.0s
    #    Crossfade: 0.4s -> Expected total duration = 1.0 + 4.0 - 0.4 = 4.6s
    clip1 = tmp_path / "c1.mp4"
    clip2 = tmp_path / "c2.mp4"
    for p, color, freq in ((clip1, "red", 440), (clip2, "blue", 660)):
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=160x90:r=20:d=2.0",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:duration=2.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(p),
            ],
            check=True,
        )

    # Check --smooth-slowmo --dry-run emits minterpolate only on slowed-down clip 2 (speed 0.5 < 1.0)
    capsys.readouterr()
    rc_dry = stitch_mod.main(
        [
            str(clip1),
            str(clip2),
            "--speeds",
            "2.0",
            "0.5",
            "--smooth-slowmo",
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    dry_cmd = capsys.readouterr().out
    assert "setpts=(PTS-STARTPTS)/2.000000" in dry_cmd
    assert "setpts=(PTS-STARTPTS)/0.500000" in dry_cmd
    assert "minterpolate=fps=20" in dry_cmd
    assert "atempo=2.0000" in dry_cmd
    assert "atempo=0.5000" in dry_cmd

    out_mp4 = tmp_path / "retimed_stitched.mp4"
    rc_real = stitch_mod.main(
        [
            str(clip1),
            str(clip2),
            "--speeds",
            "2.0",
            "0.5",
            "--crossfade",
            "0.4",
            "-o",
            str(out_mp4),
        ]
    )
    assert rc_real == 0
    assert out_mp4.is_file()

    probed = stitch_mod.probe_clip(out_mp4, ffprobe_bin=ffprobe_bin)
    assert probed.duration == pytest.approx(4.6, abs=0.25)
    assert probed.has_audio is True

    manifest = json.loads(out_mp4.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["resolved_mode"] == "reencode"
    assert [c["speed"] for c in manifest["clips"]] == [2.0, 0.5]
    assert [c["source_duration_seconds"] for c in manifest["clips"]] == [
        pytest.approx(2.0, abs=0.1),
        pytest.approx(2.0, abs=0.1),
    ]
    assert [c["duration_seconds"] for c in manifest["clips"]] == [
        pytest.approx(1.0, abs=0.1),
        pytest.approx(4.0, abs=0.1),
    ]






def test_stitch_extends_video_to_full_voiceover_and_music_start_duration_window(
    tmp_path: Path,
) -> None:
    stitch_mod = _load_script("stitch_videos.py")
    prod_mod = _load_script("produce_video.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    def _make(path: Path, *args: str) -> None:
        subprocess.run([ffmpeg_bin, "-y", "-v", "error", *args, str(path)], check=True)

    def _dur(path: Path) -> float:
        out = subprocess.run(
            [ffprobe_bin, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
        return float(out.strip())

    clip1 = tmp_path / "c1.mp4"
    clip2 = tmp_path / "c2.mp4"
    for p, color in ((clip1, "0xFF0000"), (clip2, "0x0000FF")):
        _make(p, "-f", "lavfi", "-i", f"color=c={color}:s=160x90:r=20:d=2.0",
              "-pix_fmt", "yuv420p", "-c:v", "libx264")
    voiceover = tmp_path / "vo.mp3"
    _make(voiceover, "-f", "lavfi", "-i", "sine=frequency=300:duration=6.0")
    music = tmp_path / "music.mp3"
    _make(music, "-f", "lavfi", "-i", "sine=frequency=500:duration=1.0")

    base_cfg = {
        "clips": [str(clip1), str(clip2)],
        "voiceover_path": str(voiceover),
        "music_path": str(music),
        "keep_clip_audio": False,
    }

    # 1. Voiceover (6s) outlasts the 4s of video -> video is held on its last frame for the full 6s
    out1 = tmp_path / "extended.mp4"
    plan = stitch_mod.prepare_stitch_plan(
        dict(base_cfg),
        base_dir=tmp_path, script_dir=tmp_path, default_output_name="ext",
        output_override=out1,
    )
    assert plan.video_duration_seconds == pytest.approx(4.0)
    assert plan.total_duration_seconds == pytest.approx(6.0, abs=0.1)
    assert plan.resolved_mode == "reencode"
    stitch_mod.execute_stitch_plan(plan)
    assert _dur(out1) == pytest.approx(6.0, abs=0.35)

    # 2. --no-extend-to-audio keeps the video length (audio is trimmed)
    out2 = tmp_path / "trimmed.mp4"
    plan2 = stitch_mod.prepare_stitch_plan(
        {**base_cfg, "extend_to_audio": False},
        base_dir=tmp_path, script_dir=tmp_path, default_output_name="trim",
        output_override=out2,
    )
    assert plan2.total_duration_seconds == pytest.approx(4.0)
    stitch_mod.execute_stitch_plan(plan2)
    assert _dur(out2) == pytest.approx(4.0, abs=0.35)

    # 3. Music start offset + explicit duration window: music starts at 1s, plays 2s (looped)
    plan3 = stitch_mod.prepare_stitch_plan(
        {**base_cfg, "mode": "reencode", "voiceover_path": None, "music_start_seconds": 1.0,
         "music_duration_seconds": 2.0, "music_fade_out_seconds": 0.5},
        base_dir=tmp_path, script_dir=tmp_path, default_output_name="win",
        output_override=tmp_path / "window.mp4",
    )
    assert plan3.music_start_seconds == 1.0 and plan3.music_duration_seconds == 2.0
    assert plan3.total_duration_seconds == pytest.approx(4.0)
    cmd = " ".join(stitch_mod.build_ffmpeg_command(plan3, ffmpeg_bin="ffmpeg", concat_list_path=None))
    assert "adelay=1000:all=1" in cmd
    assert "apad=whole_dur=2.0000,atrim=0:2.0000" in cmd
    stitch_mod.execute_stitch_plan(plan3)
    assert _dur(tmp_path / "window.mp4") == pytest.approx(4.0, abs=0.35)

    # 4. A music window longer than the video extends the video too
    plan4 = stitch_mod.prepare_stitch_plan(
        {**base_cfg, "voiceover_path": None, "music_duration_seconds": 7.0},
        base_dir=tmp_path, script_dir=tmp_path, default_output_name="long",
        output_override=tmp_path / "long.mp4",
    )
    assert plan4.total_duration_seconds == pytest.approx(7.0)

    # 5. produce_video wires music.start_seconds / duration_seconds into stitch and sizes generation
    pplan = prod_mod.build_production_plan(
        {
            "production_name": "music_window",
            "music": {"prompt": "Ambient", "start_seconds": 2, "duration_seconds": 12},
            "videos": {"clips": [{"prompt": "A clip", "duration_seconds": 8}]},
        },
        base_dir=tmp_path, default_name="music_window",
    )
    assert pplan.music_config["duration_ms"] == 12000
    assert pplan.stitch_config["music_start_seconds"] == 2
    assert pplan.stitch_config["music_duration_seconds"] == 12


def test_extend_modes_keep_full_audio_and_generate_extension_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stitch_mod = _load_script("stitch_videos.py")
    prod_mod = _load_script("produce_video.py")
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    def _make(path: Path, *args: str) -> None:
        subprocess.run([ffmpeg_bin, "-y", "-v", "error", *args, str(path)], check=True)

    def _stream_dur(path: Path, kind: str) -> float:
        out = subprocess.run(
            [ffprobe_bin, "-v", "error", "-select_streams", kind, "-show_entries",
             "stream=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
        return float(out.strip().splitlines()[0])

    clips = []
    for name, color in (("a", "0xFF0000"), ("b", "0x0000FF")):
        p = tmp_path / f"{name}.mp4"
        _make(p, "-f", "lavfi", "-i", f"color=c={color}:s=160x90:r=20:d=2.0",
              "-pix_fmt", "yuv420p", "-c:v", "libx264")
        clips.append(p)
    vo = tmp_path / "vo.mp3"
    _make(vo, "-f", "lavfi", "-i", "sine=frequency=300:duration=8.0")

    # Whole audio is preserved (never clipped) for every extend mode
    for mode in ("hold", "loop", "slow"):
        out = tmp_path / f"{mode}.mp4"
        plan = stitch_mod.prepare_stitch_plan(
            {"clips": [str(c) for c in clips], "voiceover_path": str(vo),
             "keep_clip_audio": False, "extend_mode": mode},
            base_dir=tmp_path, script_dir=tmp_path, default_output_name=mode, output_override=out,
        )
        assert plan.total_duration_seconds == pytest.approx(8.0, abs=0.1)
        stitch_mod.execute_stitch_plan(plan)
        assert _stream_dur(out, "a") >= 7.9, mode
        assert _stream_dur(out, "v") == pytest.approx(8.0, abs=0.4), mode
        if mode == "slow":
            assert all(c.speed == pytest.approx(0.5, abs=0.02) for c in plan.clips)
        if mode == "loop":
            assert "loop=loop=-1" in " ".join(
                stitch_mod.build_ffmpeg_command(plan, ffmpeg_bin="ffmpeg", concat_list_path=None)
            )

    # extend_mode=generate: plans and generates only the missing continuation clips
    production = prod_mod.build_production_plan(
        {"production_name": "gen_ext", "videos": {"clips": [{"prompt": "Scene one", "duration_seconds": 4}]},
         "stitch": {"extend_mode": "generate"}},
        base_dir=tmp_path, default_name="gen_ext",
    )
    gap, durations = prod_mod._plan_extension_clips(
        clip_paths=clips, stitch_cfg={"extension_clip_seconds": 3}, voiceover_path=vo, music_path=None
    )
    assert gap == pytest.approx(4.0, abs=0.1)
    assert durations == [3, 3] or sum(durations) >= 4

    vseries = prod_mod._load_sibling_module("generate_video_series.py")
    calls: dict[str, Any] = {}

    def _fake_series(raw, **kwargs):
        calls["raw"] = raw
        out_dir = kwargs["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, c in enumerate(raw["clips"], start=1):
            p = out_dir / f"clip_{i:02d}.mp4"
            _make(p, "-f", "lavfi", "-i", f"color=c=green:s=160x90:r=20:d={c['duration_seconds']}",
                  "-pix_fmt", "yuv420p", "-c:v", "libx264")
            paths.append(p)
        return paths

    monkeypatch.setattr(vseries, "generate_multi_clip_series", _fake_series)
    records: dict[str, Any] = {}
    ext = prod_mod._run_extension_clips_stage(
        plan=production, clip_paths=clips, stitch_cfg={"extension_clip_seconds": 3},
        voiceover_path=vo, music_path=None, prior_stages={}, resume=False,
        gemini_api_key="k", gemini_base_url="http://x", poll_interval_seconds=0.1,
        max_wait_seconds=1.0, timeout_seconds=1.0, ca_bundle=None, stage_records=records,
    )
    assert len(ext) == len(calls["raw"]["clips"]) >= 1
    assert calls["raw"]["clips"][0]["start_image_path"].endswith("_seed_last_frame.png")
    assert records["extension"]["outputs"] == [str(p) for p in ext]
