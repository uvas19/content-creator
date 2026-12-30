"""OpenAI (ChatGPT / gpt-image-1) image generation provider."""

from __future__ import annotations

import base64
from typing import Any

import httpx

from app.core.errors import ErrorCode, GenerationError
from app.modules.images.providers.base import GeneratedImageResult, ImageReferenceInput

_OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"

_ASPECT_TO_SIZE: dict[str, tuple[str, int, int]] = {
    "1:1": ("1024x1024", 1024, 1024),
    "16:9": ("1536x1024", 1536, 1024),
    "9:16": ("1024x1536", 1024, 1536),
    "4:3": ("1536x1024", 1536, 1024),
    "3:4": ("1024x1536", 1024, 1536),
}


class OpenAIImageProvider:
    """Adapter for OpenAI image generation (gpt-image-1)."""

    name = "openai"
    credit_cost = 8

    def __init__(
        self,
        *,
        api_key: str | None,
        default_model_id: str = "gpt-image-1",
        timeout_seconds: float = 120.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self.default_model_id = default_model_id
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
        quality: str = "standard",
        model_id: str | None = None,
        reference_image: ImageReferenceInput | None = None,
    ) -> GeneratedImageResult:
        del reference_image
        if not self._api_key:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "OpenAI API key is not configured (set OPENAI_API_KEY).",
                http_status=503,
                provider=self.name,
            )

        resolved_model = model_id or self.default_model_id
        size, width, height = _ASPECT_TO_SIZE.get(aspect_ratio, ("1024x1024", 1024, 1024))
        payload: dict[str, Any] = {
            "model": resolved_model,
            "prompt": prompt,
            "size": size,
            "quality": "high" if quality == "high" else "medium",
        }
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}

        try:
            if self._http_client is not None:
                resp = await self._http_client.post(_OPENAI_IMAGES_URL, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    resp = await client.post(_OPENAI_IMAGES_URL, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_TIMEOUT,
                "OpenAI image request timed out.",
                http_status=504,
                retryable=True,
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"OpenAI image request failed: {exc}",
                http_status=502,
                retryable=True,
                provider=self.name,
            ) from exc

        if resp.status_code == 429:
            raise GenerationError(
                ErrorCode.RATE_LIMITED,
                "OpenAI rate limit reached.",
                http_status=429,
                retryable=True,
                provider=self.name,
            )
        if resp.status_code >= 400:
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            err_code = (body.get("error") or {}).get("code")
            if err_code in {"content_policy_violation", "moderation_blocked"}:
                raise GenerationError(
                    ErrorCode.POLICY_REJECTED,
                    (body.get("error") or {}).get("message") or "Prompt blocked by OpenAI safety policy.",
                    http_status=422,
                    provider=self.name,
                )
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"OpenAI image API error ({resp.status_code}): {resp.text[:300]}",
                http_status=502 if resp.status_code >= 500 else resp.status_code,
                retryable=resp.status_code >= 500,
                provider=self.name,
            )

        body = resp.json()
        items = body.get("data") or []
        b64 = items[0].get("b64_json") if items else None
        if not b64:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                "OpenAI response did not contain base64 image data.",
                http_status=502,
                provider=self.name,
            )

        return GeneratedImageResult(
            image_bytes=base64.b64decode(b64),
            mime_type="image/png",
            file_extension="png",
            model_id=resolved_model,
            width=width,
            height=height,
        )
