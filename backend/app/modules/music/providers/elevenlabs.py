"""Async ElevenLabs Music API provider refactored for backend service use."""

from __future__ import annotations

from typing import Any

from elevenlabs import AsyncElevenLabs, CompositionPlan, GenerationChunkInput
from elevenlabs.core.api_error import ApiError

from app.core.errors import ErrorCode, GenerationError
from app.modules.music.providers.base import ComposedAudioResult
from app.modules.music.schemas import (
    DEFAULT_MUSIC_MODEL_ID,
    CompositionChunkDTO,
    CompositionPlanDTO,
)


def _to_sdk_plan(plan: CompositionPlanDTO) -> CompositionPlan:
    return CompositionPlan(
        chunks=[
            GenerationChunkInput(
                text=chunk.text,
                duration_ms=chunk.duration_ms,
                positive_styles=list(chunk.positive_styles),
                negative_styles=list(chunk.negative_styles),
                context_adherence=chunk.context_adherence,
            )
            for chunk in plan.chunks
        ]
    )


def _from_sdk_plan(plan: CompositionPlan) -> CompositionPlanDTO:
    chunks: list[CompositionChunkDTO] = []
    for chunk in plan.chunks:
        chunks.append(
            CompositionChunkDTO(
                text=getattr(chunk, "text", "[Section]"),
                duration_ms=getattr(chunk, "duration_ms", 10_000),
                positive_styles=list(getattr(chunk, "positive_styles", None) or ["instrumental"]),
                negative_styles=list(getattr(chunk, "negative_styles", None) or []),
                context_adherence=getattr(chunk, "context_adherence", None) or "high",
            )
        )
    return CompositionPlanDTO(chunks=chunks)


def _infer_extension(output_format: str, content_type: str) -> str:
    fmt = output_format.lower()
    if fmt.startswith("pcm_") or "wav" in content_type or "pcm" in content_type:
        return "pcm" if fmt.startswith("pcm_") else "wav"
    if fmt.startswith("opus_") or "opus" in content_type or "ogg" in content_type:
        return "opus"
    return "mp3"


def _map_api_error(exc: ApiError) -> GenerationError:
    body = exc.body if isinstance(exc.body, dict) else {}
    detail = body.get("detail") if isinstance(body.get("detail"), dict) else {}
    error_status = detail.get("status")
    data = detail.get("data") if isinstance(detail.get("data"), dict) else {}

    if error_status == "bad_prompt":
        return GenerationError(
            ErrorCode.POLICY_REJECTED,
            "Prompt rejected by ElevenLabs (e.g. copyrighted reference or policy restriction).",
            http_status=422,
            retryable=False,
            provider="elevenlabs",
            suggestion=data.get("prompt_suggestion"),
            details={"provider_status": "bad_prompt"},
        )

    if error_status == "bad_composition_plan":
        return GenerationError(
            ErrorCode.POLICY_REJECTED,
            "Composition plan rejected by ElevenLabs (e.g. copyrighted style or lyrics).",
            http_status=422,
            retryable=False,
            provider="elevenlabs",
            suggestion=data.get("composition_plan_suggestion"),
            details={"provider_status": "bad_composition_plan"},
        )

    if exc.status_code == 429:
        return GenerationError(
            ErrorCode.RATE_LIMITED,
            "ElevenLabs rate limit reached. Please retry shortly.",
            http_status=429,
            retryable=True,
            provider="elevenlabs",
        )

    is_upstream = exc.status_code is not None and exc.status_code >= 500
    return GenerationError(
        ErrorCode.PROVIDER_ERROR,
        detail.get("message") or str(exc),
        http_status=502 if is_upstream else (exc.status_code or 502),
        retryable=is_upstream,
        provider="elevenlabs",
    )


class ElevenLabsMusicProvider:
    """Async adapter implementing MusicProvider against ElevenLabs Music v2.5."""

    name = "elevenlabs"

    def __init__(
        self,
        *,
        api_key: str | None,
        default_model_id: str = DEFAULT_MUSIC_MODEL_ID,
        timeout_seconds: float = 180.0,
        client: AsyncElevenLabs | None = None,
        httpx_client: Any = None,
    ) -> None:
        self.default_model_id = default_model_id
        self._timeout_seconds = timeout_seconds
        self._client = client
        self._httpx_client = httpx_client
        self._api_key = api_key

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self._api_key)

    def _get_client(self) -> AsyncElevenLabs:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "ElevenLabs API key is not configured on the backend (set ELEVENLABS_API_KEY).",
                http_status=503,
                provider=self.name,
            )
        self._client = AsyncElevenLabs(
            api_key=self._api_key,
            timeout=self._timeout_seconds,
            httpx_client=self._httpx_client,
        )
        return self._client

    async def create_plan(
        self,
        *,
        prompt: str,
        duration_ms: int | None = None,
        source_plan: CompositionPlanDTO | None = None,
        model_id: str | None = None,
    ) -> CompositionPlanDTO:
        client = self._get_client()
        resolved_model = model_id or self.default_model_id
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "model_id": resolved_model,
        }
        if duration_ms is not None:
            kwargs["music_length_ms"] = duration_ms
        if source_plan is not None:
            kwargs["source_composition_plan"] = _to_sdk_plan(source_plan)

        try:
            plan = await client.music.composition_plan.create(**kwargs)
        except ApiError as exc:
            raise _map_api_error(exc) from exc

        if not isinstance(plan, CompositionPlan):
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Expected chunk-based CompositionPlan from ElevenLabs, got {type(plan).__name__}.",
                http_status=502,
                provider=self.name,
            )
        return _from_sdk_plan(plan)

    async def compose(
        self,
        *,
        prompt: str | None = None,
        composition_plan: CompositionPlanDTO | None = None,
        duration_ms: int | None = None,
        force_instrumental: bool = True,
        output_format: str = "auto",
        seed: int | None = None,
        sign_with_c2pa: bool = False,
        model_id: str | None = None,
    ) -> ComposedAudioResult:
        client = self._get_client()
        resolved_model = model_id or self.default_model_id
        kwargs: dict[str, Any] = {
            "model_id": resolved_model,
            "output_format": output_format,
            "sign_with_c_2_pa": sign_with_c2pa,
        }

        expected_duration_ms = duration_ms
        if composition_plan is not None:
            kwargs["composition_plan"] = _to_sdk_plan(composition_plan)
            expected_duration_ms = composition_plan.total_duration_ms
            if seed is not None:
                kwargs["seed"] = seed
        else:
            kwargs["prompt"] = prompt
            kwargs["force_instrumental"] = force_instrumental
            if duration_ms is not None:
                kwargs["music_length_ms"] = duration_ms

        try:
            async with client.music.with_raw_response.compose(**kwargs) as response:
                song_id = response.headers.get("song-id")
                content_type = response.headers.get("content-type", "audio/mpeg").split(";")[0].strip()
                chunks: list[bytes] = []
                async for chunk in response.data:
                    if chunk:
                        chunks.append(chunk)
        except ApiError as exc:
            raise _map_api_error(exc) from exc

        audio_bytes = b"".join(chunks)
        ext = _infer_extension(output_format, content_type)
        return ComposedAudioResult(
            audio_bytes=audio_bytes,
            mime_type=content_type or "audio/mpeg",
            file_extension=ext,
            model_id=resolved_model,
            provider_ref_id=song_id,
            duration_ms=expected_duration_ms,
        )
