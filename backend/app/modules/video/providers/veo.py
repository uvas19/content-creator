"""Google Veo video generation provider with long-running operation polling."""

from __future__ import annotations

import asyncio
import base64
import time
from typing import Any

import httpx

from app.core.errors import ErrorCode, GenerationError
from app.modules.video.providers.base import GeneratedVideoResult, ReferenceImageInput

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class VeoVideoProvider:
    """Adapter for Google Veo (predictLongRunning + operation polling + image-to-video)."""

    name = "veo"
    credit_cost = 50

    def __init__(
        self,
        *,
        api_key: str | None,
        default_model_id: str = "veo-3.0-generate-001",
        poll_interval_seconds: float = 5.0,
        max_poll_seconds: float = 360.0,
        timeout_seconds: float = 120.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self.default_model_id = default_model_id
        self._poll_interval = poll_interval_seconds
        self._max_poll_seconds = max_poll_seconds
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return self._http_client is not None or bool(self._api_key)

    async def generate(
        self,
        *,
        prompt: str,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
        reference_image: ReferenceImageInput | None = None,
        model_id: str | None = None,
    ) -> GeneratedVideoResult:
        if not self._api_key and self._http_client is None:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "Gemini API key is not configured for Veo (set GEMINI_API_KEY).",
                http_status=503,
                provider=self.name,
            )

        resolved_model = model_id or self.default_model_id
        headers = {"x-goog-api-key": self._api_key or ""}

        instance: dict[str, Any] = {"prompt": prompt}
        if reference_image is not None:
            instance["image"] = {
                "bytesBase64Encoded": base64.b64encode(reference_image.image_bytes).decode("ascii"),
                "mimeType": reference_image.mime_type,
            }

        payload: dict[str, Any] = {
            "instances": [instance],
            "parameters": {
                "aspectRatio": aspect_ratio,
                "durationSeconds": duration_seconds,
            },
        }

        if self._http_client is not None:
            return await self._execute(
                self._http_client,
                resolved_model=resolved_model,
                payload=payload,
                headers=headers,
                duration_seconds=duration_seconds,
            )

        async with httpx.AsyncClient(timeout=self._timeout_seconds, follow_redirects=True) as client:
            return await self._execute(
                client,
                resolved_model=resolved_model,
                payload=payload,
                headers=headers,
                duration_seconds=duration_seconds,
            )

    async def _execute(
        self,
        client: httpx.AsyncClient,
        *,
        resolved_model: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        duration_seconds: int,
    ) -> GeneratedVideoResult:
        start_url = f"{_GEMINI_API_BASE}/models/{resolved_model}:predictLongRunning"
        start_resp = await self._request(client, "POST", start_url, headers=headers, json=payload)
        operation_name = start_resp.json().get("name")
        if not operation_name:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                "Veo did not return an operation name to poll.",
                http_status=502,
                provider=self.name,
            )

        poll_url = f"{_GEMINI_API_BASE}/{operation_name.lstrip('/')}"
        deadline = time.monotonic() + self._max_poll_seconds
        op_data: dict[str, Any] = {}

        while True:
            poll_resp = await self._request(client, "GET", poll_url, headers=headers)
            op_data = poll_resp.json()
            if op_data.get("done"):
                break
            if time.monotonic() >= deadline:
                raise GenerationError(
                    ErrorCode.PROVIDER_TIMEOUT,
                    f"Veo operation '{operation_name}' timed out after {self._max_poll_seconds:.0f}s.",
                    http_status=504,
                    retryable=True,
                    provider=self.name,
                )
            await asyncio.sleep(self._poll_interval)

        if "error" in op_data:
            err = op_data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Veo generation failed: {msg}",
                http_status=502,
                provider=self.name,
            )

        video_bytes = await self._fetch_video_bytes(client, op_data, headers=headers)
        return GeneratedVideoResult(
            video_bytes=video_bytes,
            mime_type="video/mp4",
            file_extension="mp4",
            model_id=resolved_model,
            duration_ms=duration_seconds * 1000,
            provider_ref_id=operation_name,
        )

    async def _fetch_video_bytes(
        self,
        client: httpx.AsyncClient,
        op_data: dict[str, Any],
        *,
        headers: dict[str, str],
    ) -> bytes:
        response = op_data.get("response") or {}
        gen_resp = response.get("generateVideoResponse") or {}
        samples = gen_resp.get("generatedSamples") or []
        if not samples:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                "Veo completed without returning a generated video sample.",
                http_status=502,
                provider=self.name,
            )

        video_obj = samples[0].get("video") or {}
        if video_obj.get("bytesBase64Encoded"):
            return base64.b64decode(video_obj["bytesBase64Encoded"])

        uri = video_obj.get("uri")
        if not uri:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                "Veo video sample did not include a download URI or inline bytes.",
                http_status=502,
                provider=self.name,
            )

        dl_resp = await self._request(client, "GET", uri, headers=headers)
        return dl_resp.content

    async def _request(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            resp = await client.request(method, url, headers=headers, json=json)
        except httpx.TimeoutException as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_TIMEOUT,
                "Veo API request timed out.",
                http_status=504,
                retryable=True,
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Veo API network error: {exc}",
                http_status=502,
                retryable=True,
                provider=self.name,
            ) from exc

        if resp.status_code == 429:
            raise GenerationError(
                ErrorCode.RATE_LIMITED,
                "Veo rate limit reached.",
                http_status=429,
                retryable=True,
                provider=self.name,
            )
        if resp.status_code >= 400:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Veo API error ({resp.status_code}): {resp.text[:300]}",
                http_status=502 if resp.status_code >= 500 else resp.status_code,
                retryable=resp.status_code >= 500,
                provider=self.name,
            )
        return resp
