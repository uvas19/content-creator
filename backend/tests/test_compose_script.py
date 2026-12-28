"""Tests for standalone scripts/compose_music_from_plan.py."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "compose_music_from_plan.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("compose_music_from_plan", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standalone_compose_script_reads_chunks_and_saves_audio_in_same_dir(
    tmp_path: Path,
) -> None:
    mod = _load_script_module()
    captured: dict[str, Any] = {}

    class _MockElevenLabsHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            captured["path"] = self.path
            captured["xi_api_key"] = self.headers.get("xi-api-key")
            captured["json"] = json.loads(raw.decode("utf-8"))

            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("song-id", "song_standalone_99")
            self.send_header("request-id", "req_standalone_1")
            self.end_headers()
            self.wfile.write(b"ID3standalone-composed-mp3")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockElevenLabsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Place JSON in a dedicated subdirectory and verify output lands in that same directory
        work_dir = tmp_path / "my_tracks"
        work_dir.mkdir()
        plan_json = work_dir / "intro_theme.json"
        plan_json.write_text(
            json.dumps(
                {
                    "chunks": [
                        {
                            "text": "[Intro] Warm Rhodes chords",
                            "duration_ms": 10_000,
                            "positive_styles": ["lofi", "warm rhodes", "82 bpm"],
                            "negative_styles": ["vocals"],
                            "context_adherence": "high",
                        }
                    ],
                    "seed": 42,
                }
            ),
            encoding="utf-8",
        )

        exit_code = mod.main(
            [
                str(plan_json),
                "--api-key",
                "test-standalone-key",
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--output-format",
                "mp3_48000_192",
            ]
        )
        assert exit_code == 0

        expected_mp3 = work_dir / "output" / "music" / "intro_theme.mp3"
        assert expected_mp3.is_file()
        assert not (work_dir / "intro_theme.mp3").exists()
        assert expected_mp3.read_bytes() == b"ID3standalone-composed-mp3"

        assert captured["path"] == "/v1/music?output_format=mp3_48000_192"
        assert captured["xi_api_key"] == "test-standalone-key"
        assert captured["json"] == {
            "composition_plan": {
                "chunks": [
                    {
                        "text": "[Intro] Warm Rhodes chords",
                        "duration_ms": 10_000,
                        "positive_styles": ["lofi", "warm rhodes", "82 bpm"],
                        "negative_styles": ["vocals"],
                        "context_adherence": "high",
                    }
                ]
            },
            "model_id": "music_v2_5",
            "seed": 42,
        }
    finally:
        server.shutdown()
        server.server_close()
