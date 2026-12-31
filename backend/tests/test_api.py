"""End-to-end API and provider tests for the multi-module Content Creator backend."""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from elevenlabs import AsyncElevenLabs, CompositionPlan, GenerationChunkInput
from elevenlabs.core.api_error import ApiError
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.core.errors import ErrorCode, GenerationError
from app.core.jobs import JobStatus
from app.core.telemetry import TelemetryLogStore, create_logged_http_client
from app.main import create_app
from app.modules.elevenlabs_proxy.service import ElevenLabsProxyService
from app.modules.images.providers.base import GeneratedImageResult
from app.modules.images.providers.nano_banana import NanoBananaImageProvider
from app.modules.images.providers.openai import OpenAIImageProvider
from app.modules.music.providers.base import ComposedAudioResult
from app.modules.music.providers.elevenlabs import ElevenLabsMusicProvider
from app.modules.music.schemas import CompositionChunkDTO, CompositionPlanDTO
from app.modules.speech.providers.base import SynthesizedSpeechResult
from app.modules.speech.providers.elevenlabs import ElevenLabsSpeechProvider
from app.modules.speech.schemas import SpeechVoiceProfilesDTO, VoiceDTO, VoiceSettingsDTO
from app.modules.video.providers.base import GeneratedVideoResult, ReferenceImageInput
from app.modules.video.providers.veo import VeoVideoProvider


class FakeMusicProvider:
    name = "elevenlabs"
    default_model_id = "music_v2_5"
    is_configured = True

    def __init__(self, *, fail_error: GenerationError | None = None) -> None:
        self.fail_error = fail_error
        self.compose_calls = 0

    async def create_plan(self, **kwargs: Any) -> CompositionPlanDTO:
        return CompositionPlanDTO(
            chunks=[
                CompositionChunkDTO(
                    text="[Intro]",
                    duration_ms=kwargs.get("duration_ms") or 10_000,
                    positive_styles=["cinematic", "warm piano", "instrumental"],
                    negative_styles=["vocals"],
                )
            ]
        )

    async def compose(self, **kwargs: Any) -> ComposedAudioResult:
        self.compose_calls += 1
        if self.fail_error is not None:
            raise self.fail_error
        plan = kwargs.get("composition_plan")
        duration = plan.total_duration_ms if plan is not None else kwargs.get("duration_ms") or 30_000
        return ComposedAudioResult(
            audio_bytes=b"ID3fake-mp3-audio",
            mime_type="audio/mpeg",
            file_extension="mp3",
            model_id=kwargs.get("model_id") or self.default_model_id,
            provider_ref_id="song_abc123",
            duration_ms=duration,
        )


class FakeImageProvider:
    is_configured = True

    def __init__(self, name: str, model_id: str, credit_cost: int) -> None:
        self.name = name
        self.default_model_id = model_id
        self.credit_cost = credit_cost

    async def generate(self, **kwargs: Any) -> GeneratedImageResult:
        return GeneratedImageResult(
            image_bytes=b"\x89PNG\r\n\x1a\nfake-image",
            mime_type="image/png",
            file_extension="png",
            model_id=kwargs.get("model_id") or self.default_model_id,
            width=1536,
            height=1024,
        )


class FakeVideoProvider:
    name = "veo"
    default_model_id = "gemini-omni-1.2-flash"
    credit_cost = 50
    is_configured = True

    def __init__(self) -> None:
        self.last_reference_image: ReferenceImageInput | None = None

    async def generate(self, **kwargs: Any) -> GeneratedVideoResult:
        self.last_reference_image = kwargs.get("reference_image")
        return GeneratedVideoResult(
            video_bytes=b"\x00\x00\x00\x18ftypmp42fake-video",
            mime_type="video/mp4",
            file_extension="mp4",
            model_id=kwargs.get("model_id") or self.default_model_id,
            duration_ms=(kwargs.get("duration_seconds") or 8) * 1000,
            provider_ref_id="v1_omni_interaction_42",
        )


class FakeSpeechProvider:
    name = "elevenlabs"
    default_model_id = "eleven_v4"
    is_configured = True

    def __init__(self) -> None:
        self.last_call: dict[str, Any] = {}

    def get_voice_profiles(self) -> SpeechVoiceProfilesDTO:
        return SpeechVoiceProfilesDTO(
            configured_voices={"en": "voice_en_custom", "hi": "voice_hi_custom"},
            recommended_voices={"en": "voice_en_custom", "hi": "voice_hi_custom"},
        )

    async def list_voices(self) -> list[VoiceDTO]:
        return [
            VoiceDTO(
                voice_id="voice_en_custom",
                name="My English Narrator",
                category="cloned",
                labels={"language": "en"},
                preview_url="https://example.com/en.mp3",
                pinned=True,
                language="en",
            ),
            VoiceDTO(
                voice_id="voice_hi_custom",
                name="My Hindi Narrator",
                category="cloned",
                labels={"language": "hi"},
                preview_url="https://example.com/hi.mp3",
                pinned=True,
                language="hi",
            ),
        ]

    async def get_voice(self, voice_id: str) -> VoiceDTO:
        return VoiceDTO(
            voice_id=voice_id,
            name=f"Resolved {voice_id}",
            category="custom",
            labels={"source": "lookup"},
            preview_url=f"https://example.com/{voice_id}.mp3",
        )

    async def synthesize(self, **kwargs: Any) -> SynthesizedSpeechResult:
        self.last_call = dict(kwargs)
        return SynthesizedSpeechResult(
            audio_bytes=b"ID3fake-voiceover-mp3",
            mime_type="audio/mpeg",
            file_extension="mp3",
            model_id=kwargs.get("model_id") or self.default_model_id,
            provider_ref_id="req_tts_001",
            duration_ms=4_000,
        )


def _make_test_app(
    tmp_path: Path,
    *,
    music_provider: FakeMusicProvider | None = None,
    speech_provider: FakeSpeechProvider | None = None,
    video_provider: FakeVideoProvider | None = None,
    default_credits: int = 1000,
):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        default_user_credits=default_credits,
    )
    return create_app(
        settings,
        music_providers={"elevenlabs": music_provider or FakeMusicProvider()},
        speech_providers={"elevenlabs": speech_provider or FakeSpeechProvider()},
        image_providers={
            "nano_banana": FakeImageProvider("nano_banana", "gemini-2.5-flash-image", 5),
            "openai": FakeImageProvider("openai", "gpt-image-1", 8),
        },
        video_providers={"veo": video_provider or FakeVideoProvider()},
    )


async def test_catalog_and_music_presets(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        models_resp = await client.get("/api/v1/models")
        assert models_resp.status_code == 200
        models = models_resp.json()
        providers = {(m["modality"], m["provider"]) for m in models}
        assert providers == {
            ("music", "elevenlabs"),
            ("speech", "elevenlabs"),
            ("image", "nano_banana"),
            ("image", "openai"),
            ("video", "veo"),
        }

        presets_resp = await client.get("/api/v1/music/presets")
        assert presets_resp.status_code == 200
        presets = presets_resp.json()
        assert len(presets) == 2
        assert {p["id"] for p in presets} == {"cinematic_video_plan", "youtube_background_plan"}


async def test_music_plan_and_async_compose_with_idempotency(tmp_path: Path) -> None:
    music_provider = FakeMusicProvider()
    app = _make_test_app(tmp_path, music_provider=music_provider)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Draft a composition plan (sync, 0 credits)
        plan_resp = await client.post(
            "/api/v1/projects/proj_1/music/plans",
            json={"prompt": "Warm cinematic background score", "duration_ms": 20_000},
        )
        assert plan_resp.status_code == 200
        plan = plan_resp.json()
        assert len(plan["chunks"]) == 1

        # 2. Enqueue compose job with Idempotency-Key (twice -> deduplicated)
        headers = {"Idempotency-Key": "req-music-001", "X-User-Id": "alice"}
        job_resp_1 = await client.post(
            "/api/v1/projects/proj_1/music/jobs",
            headers=headers,
            json={"composition_plan": plan},
        )
        assert job_resp_1.status_code == 202
        job_1 = job_resp_1.json()

        job_resp_2 = await client.post(
            "/api/v1/projects/proj_1/music/jobs",
            headers=headers,
            json={"composition_plan": plan},
        )
        assert job_resp_2.status_code == 202
        assert job_resp_2.json()["id"] == job_1["id"]

        # 3. Wait for job completion and download stored MP3
        await app.state.jobs.wait_for_job(job_1["id"])
        assert music_provider.compose_calls == 1

        status_resp = await client.get(f"/api/v1/jobs/{job_1['id']}", headers={"X-User-Id": "alice"})
        assert status_resp.status_code == 200
        done_job = status_resp.json()
        assert done_job["status"] == JobStatus.COMPLETED.value
        assert done_job["asset_id"] is not None

        content_resp = await client.get(done_job["asset_url"], headers={"X-User-Id": "alice"})
        assert content_resp.status_code == 200
        assert content_resp.content == b"ID3fake-mp3-audio"

        # Asset belongs to alice only; bob gets 404
        forbidden_resp = await client.get(
            f"/api/v1/assets/{done_job['asset_id']}",
            headers={"X-User-Id": "bob"},
        )
        assert forbidden_resp.status_code == 404


async def test_cross_module_image_to_video_asset_chaining(tmp_path: Path) -> None:
    video_provider = FakeVideoProvider()
    app = _make_test_app(tmp_path, video_provider=video_provider)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Step 1: Generate an image with Nano Banana
        img_job_resp = await client.post(
            "/api/v1/projects/proj_vid/images/jobs",
            json={"provider": "nano_banana", "prompt": "Futuristic studio desk at dusk"},
        )
        assert img_job_resp.status_code == 202
        img_job_id = img_job_resp.json()["id"]
        img_job = await app.state.jobs.wait_for_job(img_job_id)
        assert img_job.status == JobStatus.COMPLETED
        assert img_job.asset_id is not None

        # Step 2: Animate that image with Google Veo via reference_image_asset_id
        vid_job_resp = await client.post(
            "/api/v1/projects/proj_vid/videos/jobs",
            json={
                "provider": "veo",
                "prompt": "Slow cinematic camera push-in",
                "reference_image_asset_id": img_job.asset_id,
                "duration_seconds": 8,
            },
        )
        assert vid_job_resp.status_code == 202
        vid_job = await app.state.jobs.wait_for_job(vid_job_resp.json()["id"])
        assert vid_job.status == JobStatus.COMPLETED
        assert vid_job.asset_id is not None

        # Verify Veo received the stored image bytes and lineage was recorded
        assert video_provider.last_reference_image is not None
        assert video_provider.last_reference_image.image_bytes == b"\x89PNG\r\n\x1a\nfake-image"

        assets_resp = await client.get("/api/v1/projects/proj_vid/assets")
        assert assets_resp.status_code == 200
        assets = assets_resp.json()
        assert len(assets) == 2
        video_asset = next(a for a in assets if a["kind"] == "video")
        assert video_asset["parent_asset_ids"] == [img_job.asset_id]


async def test_failed_job_refunds_credits_and_exposes_suggestion(tmp_path: Path) -> None:
    policy_err = GenerationError(
        ErrorCode.POLICY_REJECTED,
        "Prompt rejected by ElevenLabs.",
        http_status=422,
        provider="elevenlabs",
        suggestion="An epic orchestral rock instrumental",
    )
    app = _make_test_app(
        tmp_path,
        music_provider=FakeMusicProvider(fail_error=policy_err),
        default_credits=100,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/projects/proj_err/music/jobs",
            json={"prompt": "Sounds like Bohemian Rhapsody", "duration_ms": 60_000},
        )
        assert resp.status_code == 202
        job = await app.state.jobs.wait_for_job(resp.json()["id"])
        assert job.status == JobStatus.FAILED
        assert job.error is not None
        assert job.error["code"] == ErrorCode.POLICY_REJECTED.value
        assert job.error["suggestion"] == "An epic orchestral rock instrumental"

        # Credits must be refunded back to full balance
        credits_resp = await client.get("/api/v1/credits")
        assert credits_resp.json()["balance"] == 100


async def test_insufficient_credits_returns_402(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path, default_credits=10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/projects/proj_low/videos/jobs",
            json={"provider": "veo", "prompt": "Drone shot over mountains"},
        )
        assert resp.status_code == 402
        assert resp.json()["error"]["code"] == ErrorCode.INSUFFICIENT_CREDITS.value


async def test_elevenlabs_provider_captures_song_id_and_maps_bad_prompt() -> None:
    mock_sdk = MagicMock()
    mock_sdk.music.composition_plan.create = AsyncMock(
        return_value=CompositionPlan(
            chunks=[
                GenerationChunkInput(
                    text="[Intro]",
                    duration_ms=10_000,
                    positive_styles=["ambient", "warm synth"],
                    negative_styles=["vocals"],
                )
            ]
        )
    )

    async def _audio_gen() -> AsyncIterator[bytes]:
        yield b"ID3"
        yield b"audio"

    @asynccontextmanager
    async def _raw_compose(**kwargs: Any):
        raw_resp = MagicMock()
        raw_resp.headers = {"song-id": "song_live_999", "content-type": "audio/mpeg"}
        raw_resp.data = _audio_gen()
        yield raw_resp

    mock_sdk.music.with_raw_response.compose = _raw_compose
    provider = ElevenLabsMusicProvider(api_key=None, client=mock_sdk)

    plan = await provider.create_plan(prompt="Calm synth intro", duration_ms=10_000)
    assert plan.total_duration_ms == 10_000

    result = await provider.compose(composition_plan=plan)
    assert result.audio_bytes == b"ID3audio"
    assert result.provider_ref_id == "song_live_999"
    assert result.file_extension == "mp3"

    # Now simulate bad_prompt ApiError
    @asynccontextmanager
    async def _failing_compose(**kwargs: Any):
        raise ApiError(
            status_code=400,
            body={
                "detail": {
                    "status": "bad_prompt",
                    "data": {"prompt_suggestion": "Original retro synth instrumental"},
                }
            },
        )
        yield  # pragma: no cover

    mock_sdk.music.with_raw_response.compose = _failing_compose
    with pytest.raises(GenerationError) as exc_info:
        await provider.compose(prompt="Copyrighted song")
    assert exc_info.value.code == ErrorCode.POLICY_REJECTED
    assert exc_info.value.suggestion == "Original retro synth instrumental"


async def test_nano_banana_openai_and_veo_http_adapters() -> None:
    png_b64 = base64.b64encode(b"png-bytes").decode("ascii")
    mp4_b64 = base64.b64encode(b"mp4-bytes").decode("ascii")
    poll_count = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if ":generateContent" in url:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"inlineData": {"mimeType": "image/png", "data": png_b64}}
                                ]
                            }
                        }
                    ]
                },
            )
        if "api.openai.com/v1/images/generations" in url:
            return httpx.Response(200, json={"data": [{"b64_json": png_b64}]})
        if url.endswith("/v1beta/interactions") and request.method == "POST":
            omni_body = json.loads(request.content.decode("utf-8"))
            captured_omni_bodies.append(omni_body)
            return httpx.Response(
                200,
                json={"id": "v1_omni_1", "object": "interaction", "status": "in_progress"},
            )
        if url.endswith("/v1beta/interactions/v1_omni_1") and request.method == "GET":
            omni_poll_count["n"] += 1
            if omni_poll_count["n"] == 1:
                return httpx.Response(
                    200,
                    json={"id": "v1_omni_1", "object": "interaction", "status": "in_progress"},
                )
            return httpx.Response(
                200,
                json={
                    "id": "v1_omni_1",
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
                },
            )
        if ":predictLongRunning" in url:
            return httpx.Response(200, json={"name": "models/veo-3.1/operations/op-1"})
        if "operations/op-1" in url:
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return httpx.Response(200, json={"name": "models/veo-3.1/operations/op-1", "done": False})
            return httpx.Response(
                200,
                json={
                    "name": "models/veo-3.1/operations/op-1",
                    "done": True,
                    "response": {
                        "generateVideoResponse": {
                            "generatedSamples": [{"video": {"bytesBase64Encoded": mp4_b64}}]
                        }
                    },
                },
            )
        return httpx.Response(404)

    omni_poll_count = {"n": 0}
    captured_omni_bodies: list[dict[str, Any]] = []

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        nb = NanoBananaImageProvider(api_key="test-key", http_client=http_client)
        nb_res = await nb.generate(prompt="Sunset studio", aspect_ratio="16:9")
        assert nb_res.image_bytes == b"png-bytes"
        assert nb_res.mime_type == "image/png"

        oai = OpenAIImageProvider(api_key="test-key", http_client=http_client)
        oai_res = await oai.generate(prompt="Minimalist logo", aspect_ratio="1:1")
        assert oai_res.image_bytes == b"png-bytes"
        assert oai_res.width == 1024

        # 1. Default Gemini Developer API path -> gemini-omni-1.2-flash via POST /v1beta/interactions
        veo = VeoVideoProvider(
            api_key="test-key",
            poll_interval_seconds=0.0,
            max_poll_seconds=5.0,
            http_client=http_client,
        )
        assert veo.default_model_id == "gemini-omni-1.2-flash"
        veo_res = await veo.generate(
            prompt="Camera panning across studio",
            reference_image=ReferenceImageInput(image_bytes=b"png-bytes", mime_type="image/png"),
        )
        assert veo_res.video_bytes == b"mp4-bytes"
        assert veo_res.model_id == "gemini-omni-1.2-flash"
        assert veo_res.provider_ref_id == "v1_omni_1"
        assert omni_poll_count["n"] == 2
        assert captured_omni_bodies[0]["model"] == "gemini-omni-1.2-flash"
        assert captured_omni_bodies[0]["response_format"] == {
            "type": "video",
            "aspect_ratio": "16:9",
            "duration": "8s",
        }
        assert captured_omni_bodies[0]["generation_config"] == {
            "video_config": {"task": "image_to_video"}
        }
        assert captured_omni_bodies[0]["input"][0]["type"] == "image"
        assert captured_omni_bodies[0]["input"][1] == {
            "type": "text",
            "text": "Camera panning across studio",
        }

        # 2. Retired veo-* model ID on generativelanguage.googleapis.com auto-routes to gemini-omni-1.2-flash
        rerouted_res = await veo.generate(
            prompt="Auto-rerouted retired Veo request",
            model_id="veo-3.0-generate-001",
        )
        assert rerouted_res.model_id == "gemini-omni-1.2-flash"
        assert captured_omni_bodies[1]["model"] == "gemini-omni-1.2-flash"
        assert captured_omni_bodies[1]["input"] == "Auto-rerouted retired Veo request"

        # 3. Vertex AI endpoint preserves explicit veo-* :predictLongRunning flow
        vertex_veo = VeoVideoProvider(
            api_key="test-key",
            default_model_id="veo-3.1-generate-001",
            base_url="https://us-central1-aiplatform.googleapis.com/v1/projects/demo/locations/us-central1/publishers/google",
            poll_interval_seconds=0.0,
            max_poll_seconds=5.0,
            http_client=http_client,
        )
        vertex_res = await vertex_veo.generate(prompt="Vertex Veo clip")
        assert vertex_res.video_bytes == b"mp4-bytes"
        assert vertex_res.model_id == "veo-3.1-generate-001"
        assert vertex_res.provider_ref_id == "models/veo-3.1/operations/op-1"
        assert poll_count["n"] == 2


async def test_speech_voices_profiles_and_bilingual_tts_jobs(tmp_path: Path) -> None:
    speech_provider = FakeSpeechProvider()
    app = _make_test_app(tmp_path, speech_provider=speech_provider)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        profiles_resp = await client.get("/api/v1/speech/profiles")
        assert profiles_resp.status_code == 200
        assert profiles_resp.json()["configured_voices"] == {
            "en": "voice_en_custom",
            "hi": "voice_hi_custom",
        }

        voices_resp = await client.get("/api/v1/speech/voices")
        assert voices_resp.status_code == 200
        voices = voices_resp.json()
        assert [v["voice_id"] for v in voices] == ["voice_en_custom", "voice_hi_custom"]

        lookup_resp = await client.get("/api/v1/speech/voices/custom_20char_voice")
        assert lookup_resp.status_code == 200
        assert lookup_resp.json()["name"] == "Resolved custom_20char_voice"

        # Hindi Devanagari text without explicit voice_id auto-selects pinned Hindi voice ('voice_hi_custom')
        hi_job_resp = await client.post(
            "/api/v1/projects/proj_vo/speech/jobs",
            json={
                "text": "नमस्ते दोस्तों, आज हम एक नया वीडियो बना रहे हैं।",
            },
        )
        assert hi_job_resp.status_code == 202
        hi_job = await app.state.jobs.wait_for_job(hi_job_resp.json()["id"])
        assert hi_job.status == JobStatus.COMPLETED
        assert speech_provider.last_call["voice_id"] == "voice_hi_custom"
        assert speech_provider.last_call["language_code"] == "hi"

        asset_resp = await client.get(f"/api/v1/assets/{hi_job.asset_id}")
        assert asset_resp.status_code == 200
        asset = asset_resp.json()
        assert asset["kind"] == "audio"
        assert asset["metadata"]["audio_subtype"] == "voiceover"
        assert asset["metadata"]["language"] == "hi"
        assert asset["metadata"]["voice_id"] == "voice_hi_custom"

        content_resp = await client.get(asset["download_url"])
        assert content_resp.status_code == 200
        assert content_resp.content == b"ID3fake-voiceover-mp3"


async def test_elevenlabs_speech_provider_pinned_voices_and_language_code_guard() -> None:
    # Unconfigured provider returns starter fallback voices with pinned EN/HI overrides first
    unconfigured = ElevenLabsSpeechProvider(
        api_key=None,
        pinned_voice_ids={"en": "my_en_voice", "hi": "my_hi_voice"},
    )
    fallback_voices = await unconfigured.list_voices()
    assert fallback_voices[0].voice_id == "my_en_voice"
    assert fallback_voices[0].pinned is True and fallback_voices[0].language == "en"
    assert fallback_voices[1].voice_id == "my_hi_voice"
    assert fallback_voices[1].pinned is True and fallback_voices[1].language == "hi"

    # Configured provider resolves shared library pinned voice via voices.get and guards language_code
    mock_sdk = MagicMock()
    raw_en_voice = MagicMock()
    raw_en_voice.voice_id = "v_en_1"
    raw_en_voice.name = "English Cloned"
    raw_en_voice.category = "cloned"
    raw_en_voice.description = "Custom EN narrator"
    raw_en_voice.labels = {"accent": "american"}
    raw_en_voice.preview_url = "https://example.com/en.mp3"

    raw_hi_voice = MagicMock()
    raw_hi_voice.voice_id = "v_hi_shared"
    raw_hi_voice.name = "Hindi Shared Voice"
    raw_hi_voice.category = "professional"
    raw_hi_voice.description = "Hindi library narrator"
    raw_hi_voice.labels = {"language": "hindi"}
    raw_hi_voice.preview_url = "https://example.com/hi.mp3"

    voices_resp = MagicMock()
    voices_resp.voices = [raw_en_voice]
    mock_sdk.voices.get_all = AsyncMock(return_value=voices_resp)
    mock_sdk.voices.get = AsyncMock(return_value=raw_hi_voice)

    captured_kwargs: list[dict[str, Any]] = []

    async def _tts_chunks() -> AsyncIterator[bytes]:
        yield b"ID3"
        yield b"tts-bytes"

    @asynccontextmanager
    async def _raw_convert(voice_id: str, **kwargs: Any):
        captured_kwargs.append({"voice_id": voice_id, **kwargs})
        raw_resp = MagicMock()
        raw_resp.headers = {"request-id": "req_live_77", "content-type": "audio/mpeg"}
        raw_resp.data = _tts_chunks()
        yield raw_resp

    mock_sdk.text_to_speech.with_raw_response.convert = _raw_convert
    provider = ElevenLabsSpeechProvider(
        api_key=None,
        client=mock_sdk,
        pinned_voice_ids={"en": "v_en_1", "hi": "v_hi_shared"},
    )

    voices = await provider.list_voices()
    assert [v.voice_id for v in voices[:2]] == ["v_en_1", "v_hi_shared"]
    assert voices[1].pinned is True and voices[1].language == "hi"
    mock_sdk.voices.get.assert_awaited_once_with("v_hi_shared")

    assert provider.default_model_id == "eleven_v4"

    # 1. Default eleven_v4 forwards language_code="hi" and ONLY v4-compatible VoiceSettings
    #    (stability, similarity_boost, optional clone_strength; omitting style, speed, use_speaker_boost)
    v4_synth = await provider.synthesize(
        voice_id="v_hi_shared",
        text="[warm, measured] नमस्ते",
        language_code="hi",
        voice_settings=VoiceSettingsDTO(
            stability=0.55,
            similarity_boost=0.8,
            clone_strength=0.25,
            style=0.4,
            speed=1.15,
            use_speaker_boost=True,
        ),
    )
    v4_call = captured_kwargs[-1]
    assert v4_call["model_id"] == "eleven_v4"
    assert v4_call["language_code"] == "hi"
    v4_vs = v4_call["voice_settings"].model_dump(exclude_none=True)
    assert v4_vs == {
        "stability": 0.55,
        "similarity_boost": 0.8,
        "clone_strength": 0.25,
    }
    assert v4_synth.model_id == "eleven_v4"
    assert v4_synth.audio_bytes == b"ID3tts-bytes"
    assert v4_synth.provider_ref_id == "req_live_77"

    # 2. eleven_v4_turbo also uses v4 VoiceSettings and forwards language_code
    await provider.synthesize(
        voice_id="v_en_1",
        text="[excited] Welcome back!",
        model_id="eleven_v4_turbo",
        language_code="en",
    )
    turbo_call = captured_kwargs[-1]
    assert turbo_call["model_id"] == "eleven_v4_turbo"
    assert turbo_call["language_code"] == "en"
    assert turbo_call["voice_settings"].model_dump(exclude_none=True) == {
        "stability": 0.5,
        "similarity_boost": 0.75,
    }

    # 3. Legacy eleven_multilingual_v2 still omits language_code and keeps v2 VoiceSettings
    await provider.synthesize(
        voice_id="v_hi_shared",
        text="नमस्ते",
        model_id="eleven_multilingual_v2",
        language_code="hi",
    )
    v2_call = captured_kwargs[-1]
    assert "language_code" not in v2_call
    assert "speed" in v2_call["voice_settings"].model_dump(exclude_none=True)


async def test_inbound_api_logging_toggle_and_header(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Default: inbound API logging is OFF
        cfg_resp = await client.get("/api/v1/debug/logging")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json() == {"log_api_requests": False, "log_outbound_providers": True}

        r1 = await client.get("/api/v1/credits")
        assert r1.status_code == 200
        assert "x-request-id" in r1.headers
        assert (await client.get("/api/v1/debug/logs")).json() == []

        # Per-request header X-Debug-Log: 1 logs that request & response
        r2 = await client.post(
            "/api/v1/projects/proj_dbg/music/plans",
            headers={"X-Debug-Log": "1"},
            json={"prompt": "Calm ambient piano", "duration_ms": 15_000},
        )
        assert r2.status_code == 200
        logs = (await client.get("/api/v1/debug/logs")).json()
        assert len(logs) == 1
        assert logs[0]["direction"] == "inbound_api"
        assert logs[0]["method"] == "POST"
        assert logs[0]["url"] == "/api/v1/projects/proj_dbg/music/plans"
        assert logs[0]["status_code"] == 200
        assert logs[0]["request_body"]["prompt"] == "Calm ambient piano"
        assert len(logs[0]["response_body"]["chunks"]) == 1

        # Toggle runtime inbound logging ON globally via PUT /api/v1/debug/logging
        toggle_resp = await client.put(
            "/api/v1/debug/logging",
            json={"log_api_requests": True},
        )
        assert toggle_resp.json()["log_api_requests"] is True

        await client.get("/api/v1/credits")
        logs_after = (await client.get("/api/v1/debug/logs")).json()
        assert len(logs_after) == 2
        assert logs_after[0]["url"] == "/api/v1/credits"

        # Clear logs
        del_resp = await client.delete("/api/v1/debug/logs")
        assert del_resp.status_code == 204
        assert (await client.get("/api/v1/debug/logs")).json() == []


async def test_outbound_provider_logging_redacts_secrets_and_correlates_jobs(
    tmp_path: Path,
) -> None:
    store = TelemetryLogStore(log_api_requests=False, log_outbound_providers=True)
    big_b64 = base64.b64encode(b"x" * 256).decode("ascii")

    def _mock_provider_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.elevenlabs.io/v1/text-to-speech/" in url:
            return httpx.Response(
                200,
                headers={"content-type": "audio/mpeg", "request-id": "el_req_99"},
                content=b"ID3streamed-eleven-v4-audio",
            )
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"inlineData": {"mimeType": "image/png", "data": big_b64}}
                                ]
                            }
                        }
                    ]
                },
            )
        if "api.openai.com/v1/images/generations" in url:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"data": [{"b64_json": big_b64}]},
            )
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(_mock_provider_handler)
    el_http = create_logged_http_client(
        provider="elevenlabs_speech", store=store, transport=mock_transport
    )
    nb_http = create_logged_http_client(
        provider="google_nano_banana", store=store, transport=mock_transport
    )
    oai_http = create_logged_http_client(
        provider="openai", store=store, transport=mock_transport
    )

    app = create_app(
        Settings(storage_dir=tmp_path / "storage"),
        telemetry=store,
        music_providers={"elevenlabs": FakeMusicProvider()},
        speech_providers={
            "elevenlabs": ElevenLabsSpeechProvider(
                api_key="xi-secret-elevenlabs-key",
                httpx_client=el_http,
            )
        },
        image_providers={
            "nano_banana": NanoBananaImageProvider(
                api_key="goog-secret-gemini-key",
                http_client=nb_http,
            ),
            "openai": OpenAIImageProvider(
                api_key="sk-secret-openai-key",
                http_client=oai_http,
            ),
        },
        video_providers={"veo": FakeVideoProvider()},
    )

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Trigger ElevenLabs v4 TTS job with X-Debug-Log: 1
            tts_resp = await client.post(
                "/api/v1/projects/proj_log/speech/jobs",
                headers={"X-Debug-Log": "1"},
                json={"voice_id": "JBFqnCBsd6RMkjVDRZzb", "text": "Hello from Eleven v4."},
            )
            assert tts_resp.status_code == 202
            tts_req_id = tts_resp.headers["x-request-id"]
            tts_job_id = tts_resp.json()["id"]
            await app.state.jobs.wait_for_job(tts_job_id)

            # 2. Trigger Google Nano Banana & OpenAI image jobs
            nb_job = (
                await client.post(
                    "/api/v1/projects/proj_log/images/jobs",
                    json={"provider": "nano_banana", "prompt": "Warm sunrise"},
                )
            ).json()
            oai_job = (
                await client.post(
                    "/api/v1/projects/proj_log/images/jobs",
                    json={"provider": "openai", "prompt": "Studio microphone"},
                )
            ).json()
            await app.state.jobs.wait_for_job(nb_job["id"])
            await app.state.jobs.wait_for_job(oai_job["id"])

            entries = (await client.get("/api/v1/debug/logs")).json()
            outbound = [e for e in entries if e["direction"] == "outbound_provider"]
            providers_logged = {e["provider"] for e in outbound}
            assert providers_logged == {"elevenlabs_speech", "google_nano_banana", "openai"}

            # Verify ElevenLabs outbound entry has job + request correlation, redacted key, and byte count
            el_entry = next(e for e in outbound if e["provider"] == "elevenlabs_speech")
            assert el_entry["request_id"] == tts_req_id
            assert el_entry["job_id"] == tts_job_id
            assert "xi-secret-elevenlabs-key" not in json.dumps(el_entry)
            assert "27 bytes" in el_entry["response_body"]

            # Verify Google & OpenAI entries redacted API keys and truncated base64 image blobs
            nb_entry = next(e for e in outbound if e["provider"] == "google_nano_banana")
            assert "goog-secret-gemini-key" not in json.dumps(nb_entry)
            assert "<base64 redacted" in json.dumps(nb_entry["response_body"])

            oai_entry = next(e for e in outbound if e["provider"] == "openai")
            assert "sk-secret-openai-key" not in json.dumps(oai_entry)
            assert "<base64 redacted" in json.dumps(oai_entry["response_body"])
    finally:
        await el_http.aclose()
        await nb_http.aclose()
        await oai_http.aclose()


async def test_openapi_swagger_spec_endpoints_examples_and_error_codes(
    tmp_path: Path,
) -> None:
    app = _make_test_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        api_spec_resp = await client.get("/api/v1/openapi.json")
        root_spec_resp = await client.get("/openapi.json")
        assert api_spec_resp.status_code == 200
        assert root_spec_resp.status_code == 200
        assert "x-request-id" in api_spec_resp.headers

        spec = api_spec_resp.json()
        assert spec == root_spec_resp.json()
        assert spec["openapi"].startswith("3.1.")
        assert spec["info"]["version"] == "1.0.0"

        # Swagger UI & ReDoc work under /api/v1/* (proxy-friendly) as well as root
        swagger_resp = await client.get("/api/v1/docs")
        redoc_resp = await client.get("/api/v1/redoc")
        assert swagger_resp.status_code == 200
        assert "/api/v1/openapi.json" in swagger_resp.text
        assert redoc_resp.status_code == 200
        assert "/api/v1/openapi.json" in redoc_resp.text

        # All expected tag groups are documented
        tag_names = {t["name"] for t in spec["tags"]}
        assert tag_names == {
            "platform",
            "speech",
            "music",
            "images",
            "video",
            "production",
            "elevenlabs-proxy",
            "telemetry",
        }

        # Every API endpoint across all modules is present in paths
        paths = spec["paths"]
        expected_paths = {
            "/health",
            "/api/v1/openapi.json",
            "/api/v1/models",
            "/api/v1/credits",
            "/api/v1/jobs/{job_id}",
            "/api/v1/projects/{project_id}/jobs",
            "/api/v1/projects/{project_id}/assets",
            "/api/v1/assets/{asset_id}",
            "/api/v1/assets/{asset_id}/content",
            "/api/v1/speech/profiles",
            "/api/v1/speech/voices",
            "/api/v1/speech/voices/{voice_id}",
            "/api/v1/projects/{project_id}/speech/jobs",
            "/api/v1/music/presets",
            "/api/v1/projects/{project_id}/music/plans",
            "/api/v1/projects/{project_id}/music/jobs",
            "/api/v1/proxy/elevenlabs/v1/music",
            "/api/v1/proxy/elevenlabs/v1/music/stream",
            "/api/v1/proxy/elevenlabs/v1/music/detailed",
            "/api/v1/proxy/elevenlabs/v1/music/plan",
            "/api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}",
            "/api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/stream",
            "/api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/with-timestamps",
            "/api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}/stream/with-timestamps",
            "/api/v1/projects/{project_id}/images/jobs",
            "/api/v1/projects/{project_id}/videos/jobs",
            "/api/v1/projects/{project_id}/productions/jobs",
            "/api/v1/debug/logging",
            "/api/v1/debug/logs",
        }
        assert expected_paths.issubset(set(paths.keys()))

        # Security scheme & ErrorResponseDTO schema are documented in components
        components = spec["components"]
        assert components["securitySchemes"]["UserIdHeader"]["name"] == "X-User-Id"
        assert "ErrorResponseDTO" in components["schemas"]
        assert "ErrorDetailDTO" in components["schemas"]
        assert "ErrorCode" in components["schemas"]

        # Concrete named request examples & HTTP error status codes exist on every generation route
        speech_post = paths["/api/v1/projects/{project_id}/speech/jobs"]["post"]
        speech_examples = speech_post["requestBody"]["content"]["application/json"]["examples"]
        assert {
            "english_v4_with_audio_tags",
            "hindi_devanagari_auto_profile",
            "pvc_clone_strength",
        } == set(speech_examples.keys())
        for code in ("202", "400", "402", "422", "429", "502", "503", "504"):
            assert code in speech_post["responses"]
        assert "X-Request-Id" in speech_post["responses"]["202"]["headers"]

        music_post = paths["/api/v1/projects/{project_id}/music/jobs"]["post"]
        music_examples = music_post["requestBody"]["content"]["application/json"]["examples"]
        assert {"from_quick_prompt", "from_composition_plan"} == set(music_examples.keys())

        image_post = paths["/api/v1/projects/{project_id}/images/jobs"]["post"]
        image_examples = image_post["requestBody"]["content"]["application/json"]["examples"]
        assert {"nano_banana_widescreen", "openai_high_detail_square"} == set(
            image_examples.keys()
        )

        video_post = paths["/api/v1/projects/{project_id}/videos/jobs"]["post"]
        video_examples = video_post["requestBody"]["content"]["application/json"]["examples"]
        assert {"veo_text_to_video", "veo_image_to_video_chained"} == set(video_examples.keys())
        assert "404" in video_post["responses"]

        prod_post = paths["/api/v1/projects/{project_id}/productions/jobs"]["post"]
        prod_examples = prod_post["requestBody"]["content"]["application/json"]["examples"]
        assert {"full_production", "chained_last_frame_production"} == set(prod_examples.keys())

        # Verify 1:1 ElevenLabs proxy routes document named examples & streaming response headers
        proxy_music_post = paths["/api/v1/proxy/elevenlabs/v1/music"]["post"]
        assert {"prompt_instrumental", "composition_plan_v2_5"} == set(
            proxy_music_post["requestBody"]["content"]["application/json"]["examples"].keys()
        )
        assert "song-id" in proxy_music_post["responses"]["200"]["headers"]

        proxy_tts_post = paths["/api/v1/proxy/elevenlabs/v1/text-to-speech/{voice_id}"]["post"]
        assert {
            "eleven_v4_with_audio_tags",
            "eleven_v4_hindi_pvc",
            "multilingual_v2_continuity",
        } == set(proxy_tts_post["requestBody"]["content"]["application/json"]["examples"].keys())
        assert "character-cost" in proxy_tts_post["responses"]["200"]["headers"]


async def test_elevenlabs_music_and_tts_proxy_exact_payloads_and_sdk_compatibility(
    tmp_path: Path,
) -> None:
    captured_upstream: list[dict[str, Any]] = []

    def _mock_elevenlabs_upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured_upstream.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": dict(request.url.params),
                "xi_api_key": request.headers.get("xi-api-key"),
                "json": body,
            }
        )

        if request.url.path == "/v1/music":
            if body and body.get("prompt") == "copyrighted artist":
                return httpx.Response(
                    422,
                    headers={"content-type": "application/json"},
                    json={
                        "detail": {
                            "status": "bad_prompt",
                            "message": "Copyrighted reference detected.",
                            "data": {"prompt_suggestion": "Upbeat instrumental synthwave"},
                        }
                    },
                )
            return httpx.Response(
                200,
                headers={
                    "content-type": "audio/mpeg",
                    "song-id": "song_proxy_123",
                    "request-id": "el_music_req_1",
                },
                content=b"ID3proxied-music-bytes",
            )

        if request.url.path == "/v1/music/plan":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "chunks": [
                        {
                            "text": "[Intro] Warm Rhodes",
                            "duration_ms": body.get("music_length_ms") or 10000,
                            "positive_styles": ["lofi", "warm rhodes"],
                            "negative_styles": ["vocals"],
                            "context_adherence": "high",
                        }
                    ]
                },
            )

        if request.url.path.startswith("/v1/text-to-speech/") and request.url.path.endswith(
            "/with-timestamps"
        ):
            return httpx.Response(
                200,
                headers={
                    "content-type": "application/json",
                    "request-id": "el_tts_ts_1",
                    "character-cost": "5",
                },
                json={
                    "audio_base64": base64.b64encode(b"ID3ts-audio").decode("ascii"),
                    "alignment": {
                        "characters": ["H", "i"],
                        "character_start_times_seconds": [0.0, 0.1],
                        "character_end_times_seconds": [0.1, 0.25],
                    },
                },
            )

        if request.url.path.startswith("/v1/text-to-speech/"):
            return httpx.Response(
                200,
                headers={
                    "content-type": "audio/mpeg",
                    "request-id": "el_tts_req_9",
                    "history-item-id": "hist_proxy_9",
                    "character-cost": "42",
                },
                content=b"ID3proxied-eleven-v4-tts",
            )

        return httpx.Response(404)

    store = TelemetryLogStore(log_api_requests=False, log_outbound_providers=True)
    upstream_client = create_logged_http_client(
        provider="elevenlabs_proxy",
        store=store,
        transport=httpx.MockTransport(_mock_elevenlabs_upstream),
    )

    # 1. Verify 503 when unconfigured and no xi-api-key header, plus header fallback when provided
    unconfigured_app = _make_test_app(tmp_path)
    unconfigured_app.state.elevenlabs_proxy_service = ElevenLabsProxyService(
        api_key=None,
        http_client=upstream_client,
    )
    async with AsyncClient(
        transport=ASGITransport(app=unconfigured_app), base_url="http://test"
    ) as client:
        missing_key_resp = await client.post(
            "/api/v1/proxy/elevenlabs/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb",
            json={"text": "Hello"},
        )
        assert missing_key_resp.status_code == 503
        assert missing_key_resp.json()["error"]["code"] == "PROVIDER_NOT_CONFIGURED"

        header_key_resp = await client.post(
            "/api/v1/proxy/elevenlabs/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb",
            headers={"xi-api-key": "caller-supplied-key"},
            json={"text": "Hello"},
        )
        assert header_key_resp.status_code == 200
        assert captured_upstream[-1]["xi_api_key"] == "caller-supplied-key"
        # Only "text" was supplied, so only {"text": "Hello"} was sent upstream (no injected defaults!)
        assert captured_upstream[-1]["json"] == {"text": "Hello"}

    # 2. Verify server-configured ELEVENLABS_API_KEY, exact 1:1 payloads, extra fields, error passthrough, & official SDK
    configured_app = create_app(
        Settings(
            storage_dir=tmp_path / "storage_proxy",
            elevenlabs_api_key="server-secret-xi-key",
        ),
        telemetry=store,
        music_providers={"elevenlabs": FakeMusicProvider()},
        speech_providers={"elevenlabs": FakeSpeechProvider()},
        image_providers={"nano_banana": FakeImageProvider("nano_banana", "gemini-2.5-flash-image", 4)},
        video_providers={"veo": FakeVideoProvider()},
        elevenlabs_proxy_service=ElevenLabsProxyService(
            api_key="server-secret-xi-key",
            http_client=upstream_client,
        ),
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=configured_app), base_url="http://test"
        ) as client:
            # Exact ElevenLabs Music payload (`music_length_ms`, `force_instrumental`, query `output_format`)
            music_payload = {
                "prompt": "Warm lo-fi chillhop beat",
                "music_length_ms": 20000,
                "model_id": "music_v2_5",
                "force_instrumental": True,
            }
            m_resp = await client.post(
                "/api/v1/proxy/elevenlabs/v1/music?output_format=mp3_48000_192&enable_logging=false",
                json=music_payload,
            )
            assert m_resp.status_code == 200
            assert m_resp.content == b"ID3proxied-music-bytes"
            assert m_resp.headers["song-id"] == "song_proxy_123"
            assert captured_upstream[-1] == {
                "method": "POST",
                "path": "/v1/music",
                "query": {"output_format": "mp3_48000_192", "enable_logging": "false"},
                "xi_api_key": "server-secret-xi-key",
                "json": music_payload,
            }

            # Exact ElevenLabs v4 TTS payload (no legacy style/speed injected; forward-compatible extra fields preserved)
            tts_payload = {
                "text": "[warm, measured] Welcome to Atelier.",
                "model_id": "eleven_v4",
                "language_code": "en",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.8,
                    "clone_strength": 0.15,
                },
                "future_elevenlabs_param": "preserved",
            }
            t_resp = await client.post(
                "/api/v1/proxy/elevenlabs/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb?output_format=mp3_44100_192",
                json=tts_payload,
            )
            assert t_resp.status_code == 200
            assert t_resp.content == b"ID3proxied-eleven-v4-tts"
            assert t_resp.headers["request-id"] == "el_tts_req_9"
            assert t_resp.headers["history-item-id"] == "hist_proxy_9"
            assert t_resp.headers["character-cost"] == "42"
            assert captured_upstream[-1]["json"] == tts_payload

            # TTS /with-timestamps JSON endpoint
            ts_resp = await client.post(
                "/api/v1/proxy/elevenlabs/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb/with-timestamps",
                json={"text": "Hi", "model_id": "eleven_v4"},
            )
            assert ts_resp.status_code == 200
            assert ts_resp.json()["alignment"]["characters"] == ["H", "i"]

            # Upstream 422 bad_prompt error payload passed through verbatim
            bad_resp = await client.post(
                "/api/v1/proxy/elevenlabs/v1/music",
                json={"prompt": "copyrighted artist", "music_length_ms": 15000},
            )
            assert bad_resp.status_code == 422
            assert bad_resp.json()["detail"]["status"] == "bad_prompt"

            # Official ElevenLabs Python SDK pointed directly at `/api/v1/proxy/elevenlabs`
            sdk = AsyncElevenLabs(
                api_key="frontend-dummy-token",
                base_url="http://test/api/v1/proxy/elevenlabs",
                httpx_client=client,
            )
            sdk_plan = await sdk.music.composition_plan.create(
                prompt="Minimalist tech marimba",
                music_length_ms=15000,
                model_id="music_v2_5",
            )
            assert isinstance(sdk_plan, CompositionPlan)
            assert sdk_plan.chunks[0].duration_ms == 15000
            # Server replaced dummy SDK token with configured server-secret-xi-key
            assert captured_upstream[-1]["xi_api_key"] == "server-secret-xi-key"

            sdk_music_bytes = b"".join(
                [
                    chunk
                    async for chunk in sdk.music.compose(
                        composition_plan=sdk_plan,
                        model_id="music_v2_5",
                        seed=7,
                    )
                ]
            )
            assert sdk_music_bytes == b"ID3proxied-music-bytes"

            sdk_tts_bytes = b"".join(
                [
                    chunk
                    async for chunk in sdk.text_to_speech.convert(
                        "JBFqnCBsd6RMkjVDRZzb",
                        text="[excited] Works directly with the ElevenLabs SDK!",
                        model_id="eleven_v4",
                        language_code="en",
                    )
                ]
            )
            assert sdk_tts_bytes == b"ID3proxied-eleven-v4-tts"

            # Verify outbound telemetry recorded proxied calls with secret key redacted
            logs = (await client.get("/api/v1/debug/logs")).json()
            proxy_logs = [e for e in logs if e["provider"] == "elevenlabs_proxy"]
            assert len(proxy_logs) >= 5
            assert "server-secret-xi-key" not in json.dumps(proxy_logs)
    finally:
        await upstream_client.aclose()


async def test_unified_production_pipeline_job_end_to_end(tmp_path: Path) -> None:
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg is required for unified production stitching test")

    # Build tiny valid MP3 & H.264 MP4 fixtures so ProductionService runs real ffmpeg crossfade & audio muxing
    vo_mp3 = tmp_path / "vo.mp3"
    mu_mp3 = tmp_path / "mu.mp3"
    clip_mp4 = tmp_path / "clip.mp4"
    subprocess.run(
        [ffmpeg_bin, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2", "-c:a", "libmp3lame", str(vo_mp3)],
        check=True,
    )
    subprocess.run(
        [ffmpeg_bin, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=2.0", "-c:a", "libmp3lame", str(mu_mp3)],
        check=True,
    )
    subprocess.run(
        [ffmpeg_bin, "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x2B6CB0:s=128x72:r=12:d=1.2", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(clip_mp4)],
        check=True,
    )
    vo_raw = vo_mp3.read_bytes()
    mu_raw = mu_mp3.read_bytes()
    mp4_raw = clip_mp4.read_bytes()

    class _RealBytesSpeechProvider(FakeSpeechProvider):
        async def synthesize(self, **kwargs: Any) -> SynthesizedSpeechResult:
            res = await super().synthesize(**kwargs)
            return SynthesizedSpeechResult(
                audio_bytes=vo_raw,
                mime_type="audio/mpeg",
                file_extension="mp3",
                model_id=res.model_id,
                provider_ref_id=res.provider_ref_id,
                duration_ms=1200,
            )

    class _RealBytesMusicProvider(FakeMusicProvider):
        async def compose(self, **kwargs: Any) -> ComposedAudioResult:
            res = await super().compose(**kwargs)
            return ComposedAudioResult(
                audio_bytes=mu_raw,
                mime_type="audio/mpeg",
                file_extension="mp3",
                model_id=res.model_id,
                provider_ref_id=res.provider_ref_id,
                duration_ms=res.duration_ms,
            )

    class _TrackingVideoProvider(FakeVideoProvider):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[dict[str, Any]] = []

        async def generate(self, **kwargs: Any) -> GeneratedVideoResult:
            self.calls.append(kwargs)
            return GeneratedVideoResult(
                video_bytes=mp4_raw,
                mime_type="video/mp4",
                file_extension="mp4",
                model_id=kwargs.get("model_id") or self.default_model_id,
                duration_ms=1200,
                provider_ref_id="v1_prod_omni_op",
            )

    vid_provider = _TrackingVideoProvider()
    app = _make_test_app(
        tmp_path,
        speech_provider=_RealBytesSpeechProvider(),
        music_provider=_RealBytesMusicProvider(),
        video_provider=vid_provider,
        default_credits=500,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Invalid @image:* reference fails fast with 400 and deducts 0 credits
        bad_resp = await client.post(
            "/api/v1/projects/launch-trailer/productions/jobs",
            json={
                "production_name": "invalid_ref_test",
                "images": {
                    "enabled": True,
                    "provider": "nano_banana",
                    "mode": "chained_series",
                    "steps": [{"id": "opening", "prompt": "Opening desk"}],
                },
                "videos": {
                    "clips": [
                        {
                            "prompt": "Pan across desk",
                            "start_image": "@image:nonexistent",
                            "duration_seconds": 8,
                        }
                    ]
                },
            },
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == "VALIDATION_ERROR"
        assert (await client.get("/api/v1/credits")).json()["balance"] == 500

        # 2. Full 5-stage production job (TTS: 2 + Music: 15 + 3 Images: 15 + 2 Clips: 100 = 132 credits)
        create_resp = await client.post(
            "/api/v1/projects/launch-trailer/productions/jobs",
            headers={"Idempotency-Key": "prod-idem-1"},
            json={
                "production_name": "studio_launch_master",
                "aspect_ratio": "16:9",
                "tts": {
                    "enabled": True,
                    "text": "[warm] Unified production from script to stitched master video.",
                },
                "music": {
                    "enabled": True,
                    "prompt": "Ambient piano and warm electronic pulse",
                    "force_instrumental": True,
                },
                "images": {
                    "enabled": True,
                    "provider": "nano_banana",
                    "mode": "chained_series",
                    "steps": [
                        {"id": "morning", "prompt": "Morning oak desk"},
                        {"id": "setup", "prompt": "Afternoon creator workstation"},
                        {"id": "night", "prompt": "Night studio glow"},
                    ],
                },
                "videos": {
                    "provider": "veo",
                    "model_id": "gemini-omni-1.2-flash",
                    "resolution": "720p",
                    "chain_last_frame": False,
                    "clips": [
                        {
                            "name": "clip_1",
                            "prompt": "Dolly from morning desk into workstation",
                            "start_image": "@image:morning",
                            "end_image": "@image:setup",
                            "duration_seconds": 8,
                            "speed": 2.0,
                        },
                        {
                            "name": "clip_2",
                            "prompt": "Time-lapse into glowing night studio",
                            "start_image": "@image:setup",
                            "end_image": "@image:night",
                            "duration_seconds": 8,
                            "speed": 0.5,
                        },
                    ],
                },
                "stitch": {
                    "enabled": True,
                    "crossfade_seconds": 0.2,
                    "transition": "fade",
                    "voiceover_volume": 1.0,
                    "music_volume": 0.22,
                },
            },
        )
        assert create_resp.status_code == 202
        job_data = create_resp.json()
        assert job_data["modality"] == "production"
        assert job_data["credits_reserved"] == 132
        # Expected timeline from spec: 8/2.0 (4s) + 8/0.5 (16s) - 0.2s = 19.8s
        assert job_data["metadata"]["expected_timeline_seconds"] == pytest.approx(19.8)

        settled = await app.state.jobs.wait_for_job(job_data["id"], timeout=15.0)
        assert settled.status.value == "completed"
        assert settled.asset_id is not None

        polled_job = (await client.get(f"/api/v1/jobs/{job_data['id']}")).json()
        stages_meta = polled_job["metadata"]["stages"]
        assert stages_meta["tts"]["status"] == "completed"
        assert stages_meta["music"]["status"] == "completed"
        assert stages_meta["images"]["status"] == "completed"
        assert len(stages_meta["images"]["asset_ids"]) == 3
        assert stages_meta["videos"]["status"] == "completed"
        assert len(stages_meta["videos"]["asset_ids"]) == 2
        assert stages_meta["stitch"]["status"] == "completed"

        # Both video clips received both start and end ReferenceImageInput frames
        assert len(vid_provider.calls) == 2
        assert vid_provider.calls[0]["reference_image"] is not None
        assert vid_provider.calls[0]["end_reference_image"] is not None
        assert vid_provider.calls[1]["reference_image"] is not None
        assert vid_provider.calls[1]["end_reference_image"] is not None

        # Verify credits committed (500 - 132 = 368) and master MP4 downloadable
        assert (await client.get("/api/v1/credits")).json()["balance"] == 368
        dl_resp = await client.get(polled_job["asset_url"])
        assert dl_resp.status_code == 200
        assert dl_resp.headers["content-type"] == "video/mp4"
        assert len(dl_resp.content) > 500

        # Verify all intermediate + master assets are registered in the project AssetLibrary (1 vo + 1 music + 3 images + 2 clips + 1 master = 8)
        all_assets = (await client.get("/api/v1/projects/launch-trailer/assets")).json()
        assert len(all_assets) == 8
        master_asset = next(a for a in all_assets if a["id"] == settled.asset_id)
        assert master_asset["metadata"]["production_role"] == "master_video"
        assert master_asset["metadata"]["clip_speeds"] == [2.0, 0.5]
        # Synthetic clip fixture is 1.2s each -> 1.2/2.0 (0.6s) + 1.2/0.5 (2.4s) - 0.2s crossfade = 2.8s (2800ms)
        assert master_asset["duration_ms"] == pytest.approx(2800, abs=250)
        assert len(master_asset["parent_asset_ids"]) == 7



