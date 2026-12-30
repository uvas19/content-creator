"""Google Gemini Omni 1.2 Flash (/v1beta/interactions) & Vertex Veo video generation provider."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any

import httpx

from app.core.errors import ErrorCode, GenerationError
from app.modules.video.providers.base import GeneratedVideoResult, ReferenceImageInput

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_VIDEO_MODEL_ID = "gemini-omni-1.2-flash"

logger = logging.getLogger(__name__)


def _is_omni_interactions_model(model_id: str) -> bool:
    return not model_id.strip().lower().startswith("veo-")


def _normalize_video_model_id(raw_model: str, *, base_url: str) -> str:
    cleaned = raw_model.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if (
        cleaned.lower().startswith("veo-")
        and "generativelanguage.googleapis.com" in base_url.lower()
    ):
        logger.warning(
            "Model '%s' was shut down on generativelanguage.googleapis.com; "
            "automatically routing to '%s' via /v1beta/interactions.",
            cleaned,
            DEFAULT_VIDEO_MODEL_ID,
        )
        return DEFAULT_VIDEO_MODEL_ID
    return cleaned


class VeoVideoProvider:
    """Adapter for Google Gemini Omni 1.2 Flash (`/v1beta/interactions`) with Vertex Veo fallback."""

    name = "veo"
    credit_cost = 50

    def __init__(
        self,
        *,
        api_key: str | None,
        default_model_id: str = DEFAULT_VIDEO_MODEL_ID,
        base_url: str = _GEMINI_API_BASE,
        poll_interval_seconds: float = 5.0,
        max_poll_seconds: float = 600.0,
        timeout_seconds: float = 600.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.default_model_id = _normalize_video_model_id(default_model_id, base_url=self._base_url)
        self._poll_interval = poll_interval_seconds
        self._max_poll_seconds = max_poll_seconds
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def generate(
        self,
        *,
        prompt: str,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 8,
        reference_image: ReferenceImageInput | None = None,
        end_reference_image: ReferenceImageInput | None = None,
        resolution: str | None = None,
        model_id: str | None = None,
    ) -> GeneratedVideoResult:
        if not self._api_key:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "Gemini API key is not configured for video generation (set GEMINI_API_KEY).",
                http_status=503,
                provider=self.name,
            )

        resolved_model = _normalize_video_model_id(
            model_id or self.default_model_id,
            base_url=self._base_url,
        )
        headers = {"x-goog-api-key": self._api_key or ""}

        if _is_omni_interactions_model(resolved_model):
            max_dur = 10 if (reference_image is not None and end_reference_image is not None) else 15
            clamped_duration = max(3, min(duration_seconds, max_dur))
            payload = self._build_omni_payload(
                model_id=resolved_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                duration_seconds=clamped_duration,
                reference_image=reference_image,
                end_reference_image=end_reference_image,
                resolution=resolution,
            )
            if self._http_client is not None:
                return await self._execute_omni(
                    self._http_client,
                    resolved_model=resolved_model,
                    payload=payload,
                    headers=headers,
                    duration_seconds=clamped_duration,
                )
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds, follow_redirects=True
            ) as client:
                return await self._execute_omni(
                    client,
                    resolved_model=resolved_model,
                    payload=payload,
                    headers=headers,
                    duration_seconds=clamped_duration,
                )

        # Vertex AI / legacy Veo `:predictLongRunning` flow
        instance: dict[str, Any] = {"prompt": prompt}
        if reference_image is not None:
            instance["image"] = {
                "bytesBase64Encoded": base64.b64encode(reference_image.image_bytes).decode("ascii"),
                "mimeType": reference_image.mime_type,
            }
        if end_reference_image is not None:
            instance["lastFrame"] = {
                "bytesBase64Encoded": base64.b64encode(end_reference_image.image_bytes).decode("ascii"),
                "mimeType": end_reference_image.mime_type,
            }

        parameters: dict[str, Any] = {
            "aspectRatio": aspect_ratio,
            "durationSeconds": duration_seconds,
        }
        if resolution:
            parameters["resolution"] = resolution

        veo_payload: dict[str, Any] = {
            "instances": [instance],
            "parameters": parameters,
        }

        if self._http_client is not None:
            return await self._execute_veo(
                self._http_client,
                resolved_model=resolved_model,
                payload=veo_payload,
                headers=headers,
                duration_seconds=duration_seconds,
            )

        async with httpx.AsyncClient(
            timeout=self._timeout_seconds, follow_redirects=True
        ) as client:
            return await self._execute_veo(
                client,
                resolved_model=resolved_model,
                payload=veo_payload,
                headers=headers,
                duration_seconds=duration_seconds,
            )

    @staticmethod
    def _build_omni_payload(
        *,
        model_id: str,
        prompt: str,
        aspect_ratio: str,
        duration_seconds: int,
        reference_image: ReferenceImageInput | None,
        end_reference_image: ReferenceImageInput | None = None,
        resolution: str | None = None,
    ) -> dict[str, Any]:
        response_format: dict[str, Any] = {
            "type": "video",
            "aspect_ratio": aspect_ratio,
            "duration": f"{duration_seconds}s",
        }
        if resolution:
            response_format["resolution"] = resolution

        if reference_image is not None and end_reference_image is not None:
            input_payload: Any = [
                {
                    "type": "image",
                    "mime_type": reference_image.mime_type,
                    "data": base64.b64encode(reference_image.image_bytes).decode("ascii"),
                },
                {
                    "type": "image",
                    "mime_type": end_reference_image.mime_type,
                    "data": base64.b64encode(end_reference_image.image_bytes).decode("ascii"),
                },
                {"type": "text", "text": prompt},
            ]
            return {
                "model": model_id,
                "input": input_payload,
                "response_format": response_format,
                "generation_config": {"video_config": {"task": "image_to_video"}},
            }

        if reference_image is not None:
            input_payload = [
                {
                    "type": "image",
                    "mime_type": reference_image.mime_type,
                    "data": base64.b64encode(reference_image.image_bytes).decode("ascii"),
                },
                {"type": "text", "text": prompt},
            ]
            return {
                "model": model_id,
                "input": input_payload,
                "response_format": response_format,
                "generation_config": {"video_config": {"task": "image_to_video"}},
            }

        if end_reference_image is not None:
            end_guided_prompt = (
                f"{prompt}\n"
                "Animate the scene so the final frame lands seamlessly on the provided reference image."
            )
            input_payload = [
                {
                    "type": "image",
                    "mime_type": end_reference_image.mime_type,
                    "data": base64.b64encode(end_reference_image.image_bytes).decode("ascii"),
                },
                {"type": "text", "text": end_guided_prompt},
            ]
            return {
                "model": model_id,
                "input": input_payload,
                "response_format": response_format,
            }

        return {
            "model": model_id,
            "input": prompt,
            "response_format": response_format,
        }

    def _interactions_base_url(self) -> str:
        if (
            "generativelanguage.googleapis.com" in self._base_url.lower()
            and self._base_url.endswith("/v1")
        ):
            return self._base_url[:-3] + "/v1beta"
        return self._base_url

    async def _execute_omni(
        self,
        client: httpx.AsyncClient,
        *,
        resolved_model: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        duration_seconds: int,
    ) -> GeneratedVideoResult:
        interactions_base = self._interactions_base_url()
        create_url = f"{interactions_base}/interactions"
        create_resp = await self._request(client, "POST", create_url, headers=headers, json=payload)
        interaction_data: dict[str, Any] = create_resp.json()

        interaction_id = str(interaction_data.get("id") or "interaction")
        status = str(interaction_data.get("status") or "completed").lower()
        deadline = time.monotonic() + self._max_poll_seconds

        while status in {"in_progress", "pending", "processing", "queued"}:
            if not interaction_data.get("id"):
                raise GenerationError(
                    ErrorCode.PROVIDER_ERROR,
                    "Gemini Omni interaction returned in_progress status without an interaction id.",
                    http_status=502,
                    provider=self.name,
                )
            if time.monotonic() >= deadline:
                raise GenerationError(
                    ErrorCode.PROVIDER_TIMEOUT,
                    f"Gemini Omni interaction '{interaction_id}' timed out after {self._max_poll_seconds:.0f}s.",
                    http_status=504,
                    retryable=True,
                    provider=self.name,
                )
            await asyncio.sleep(self._poll_interval)
            poll_resp = await self._request(
                client,
                "GET",
                f"{interactions_base}/interactions/{interaction_id}",
                headers=headers,
            )
            interaction_data = poll_resp.json()
            status = str(interaction_data.get("status") or "completed").lower()

        if status in {"failed", "cancelled", "canceled"} or "error" in interaction_data:
            err = interaction_data.get("error")
            msg = err.get("message") if isinstance(err, dict) else (str(err) if err else status)
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Gemini Omni video generation failed: {msg}",
                http_status=502,
                provider=self.name,
            )

        video_bytes = await self._fetch_omni_video_bytes(
            client, interaction_data, headers=headers
        )
        return GeneratedVideoResult(
            video_bytes=video_bytes,
            mime_type="video/mp4",
            file_extension="mp4",
            model_id=resolved_model,
            duration_ms=duration_seconds * 1000,
            provider_ref_id=interaction_id,
        )

    async def _fetch_omni_video_bytes(
        self,
        client: httpx.AsyncClient,
        interaction_data: dict[str, Any],
        *,
        headers: dict[str, str],
    ) -> bytes:
        steps = interaction_data.get("steps") or []
        ordered_steps = [
            *[s for s in steps if isinstance(s, dict) and s.get("type") == "model_output"],
            *[s for s in steps if isinstance(s, dict) and s.get("type") != "model_output"],
        ]
        text_messages: list[str] = []
        for step in ordered_steps:
            content_items = step.get("content") or []
            if not isinstance(content_items, list):
                continue
            for item in content_items:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type") or "").lower()
                mime_type = str(item.get("mime_type") or item.get("mimeType") or "").lower()
                if item_type == "video" or mime_type.startswith("video/"):
                    b64_data = item.get("data") or item.get("bytesBase64Encoded")
                    if b64_data:
                        return base64.b64decode(b64_data)
                    uri = item.get("uri")
                    if uri:
                        dl_resp = await self._request(client, "GET", str(uri), headers=headers)
                        return dl_resp.content
                elif step.get("type") == "model_output" and item_type == "text" and item.get("text"):
                    text_messages.append(str(item["text"]).strip())

        output_video = interaction_data.get("output_video")
        if isinstance(output_video, dict):
            if output_video.get("data"):
                return base64.b64decode(output_video["data"])
            if output_video.get("uri"):
                dl_resp = await self._request(
                    client, "GET", str(output_video["uri"]), headers=headers
                )
                return dl_resp.content

        detail = f" ({' '.join(text_messages)})" if text_messages else ""
        raise GenerationError(
            ErrorCode.PROVIDER_ERROR,
            f"Gemini Omni interaction completed without returning video data.{detail}",
            http_status=502,
            provider=self.name,
        )

    async def _execute_veo(
        self,
        client: httpx.AsyncClient,
        *,
        resolved_model: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        duration_seconds: int,
    ) -> GeneratedVideoResult:
        start_url = f"{self._base_url}/models/{resolved_model}:predictLongRunning"
        start_resp = await self._request(client, "POST", start_url, headers=headers, json=payload)
        operation_name = start_resp.json().get("name")
        if not operation_name:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                "Veo did not return an operation name to poll.",
                http_status=502,
                provider=self.name,
            )

        poll_url = f"{self._base_url}/{operation_name.lstrip('/')}"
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

        video_bytes = await self._fetch_veo_video_bytes(client, op_data, headers=headers)
        return GeneratedVideoResult(
            video_bytes=video_bytes,
            mime_type="video/mp4",
            file_extension="mp4",
            model_id=resolved_model,
            duration_ms=duration_seconds * 1000,
            provider_ref_id=operation_name,
        )

    async def _fetch_veo_video_bytes(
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
                "Google Video API request timed out.",
                http_status=504,
                retryable=True,
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Google Video API network error: {exc}",
                http_status=502,
                retryable=True,
                provider=self.name,
            ) from exc

        if resp.status_code == 429:
            raise GenerationError(
                ErrorCode.RATE_LIMITED,
                "Google Video API rate limit reached.",
                http_status=429,
                retryable=True,
                provider=self.name,
            )
        if resp.status_code >= 400:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Google Video API error ({resp.status_code}): {resp.text[:300]}",
                http_status=502 if resp.status_code >= 500 else resp.status_code,
                retryable=resp.status_code >= 500,
                provider=self.name,
            )
        return resp
