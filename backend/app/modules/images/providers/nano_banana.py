"""Google Gemini (Nano Banana) image generation provider."""

from __future__ import annotations

import base64
from typing import Any

import httpx

from app.core.errors import ErrorCode, GenerationError
from app.modules.images.providers.base import GeneratedImageResult, ImageReferenceInput

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class NanoBananaImageProvider:
    """Adapter for Google Gemini image generation (Nano Banana)."""

    name = "nano_banana"
    credit_cost = 5

    def __init__(
        self,
        *,
        api_key: str | None,
        default_model_id: str = "gemini-2.5-flash-image",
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
        del quality  # Reserved for higher-tier Nano Banana Pro models
        if not self._api_key:
            raise GenerationError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "Gemini API key is not configured (set GEMINI_API_KEY).",
                http_status=503,
                provider=self.name,
            )

        resolved_model = model_id or self.default_model_id
        url = f"{_GEMINI_API_BASE}/models/{resolved_model}:generateContent"
        parts: list[dict[str, Any]] = []
        if reference_image is not None:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": reference_image.mime_type,
                        "data": base64.b64encode(reference_image.image_bytes).decode("ascii"),
                    }
                }
            )
        parts.append({"text": prompt})
        payload: dict[str, Any] = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        }
        headers = {"x-goog-api-key": self._api_key or ""}

        data = await self._post_json(url, payload, headers)
        image_bytes, mime_type = self._extract_image(data)
        ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
        return GeneratedImageResult(
            image_bytes=image_bytes,
            mime_type=mime_type,
            file_extension=ext,
            model_id=resolved_model,
        )

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    resp = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_TIMEOUT,
                "Nano Banana image request timed out.",
                http_status=504,
                retryable=True,
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Nano Banana request failed: {exc}",
                http_status=502,
                retryable=True,
                provider=self.name,
            ) from exc

        if resp.status_code == 429:
            raise GenerationError(
                ErrorCode.RATE_LIMITED,
                "Gemini image rate limit reached.",
                http_status=429,
                retryable=True,
                provider=self.name,
            )
        if resp.status_code >= 400:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"Gemini image API error ({resp.status_code}): {resp.text[:300]}",
                http_status=502 if resp.status_code >= 500 else resp.status_code,
                retryable=resp.status_code >= 500,
                provider=self.name,
            )
        return resp.json()

    def _extract_image(self, data: dict[str, Any]) -> tuple[bytes, str]:
        candidates = data.get("candidates") or []
        for candidate in candidates:
            if candidate.get("finishReason") == "SAFETY":
                raise GenerationError(
                    ErrorCode.POLICY_REJECTED,
                    "Image prompt was blocked by Gemini safety filters.",
                    http_status=422,
                    provider=self.name,
                )
            parts = (candidate.get("content") or {}).get("parts") or []
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                    return base64.b64decode(inline["data"]), mime

        raise GenerationError(
            ErrorCode.PROVIDER_ERROR,
            "Gemini response did not include generated image data.",
            http_status=502,
            provider=self.name,
        )
