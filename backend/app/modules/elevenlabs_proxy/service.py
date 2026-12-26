"""Streaming HTTP pass-through proxy service for ElevenLabs Music and Text-to-Speech APIs."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from app.core.errors import ErrorCode, GenerationError

DEFAULT_ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"

_PASSTHROUGH_RESPONSE_HEADERS = (
    "request-id",
    "song-id",
    "history-item-id",
    "character-cost",
    "x-character-count",
    "content-disposition",
)


def _extract_passthrough_headers(headers: httpx.Headers) -> dict[str, str]:
    forwarded: dict[str, str] = {}
    for name in _PASSTHROUGH_RESPONSE_HEADERS:
        val = headers.get(name)
        if val is not None:
            forwarded[name] = val
    return forwarded


def _clean_query_params(raw_params: dict[str, Any]) -> dict[str, str | int]:
    cleaned: dict[str, str | int] = {}
    for key, val in raw_params.items():
        if val is None:
            continue
        if isinstance(val, bool):
            cleaned[key] = "true" if val else "false"
        else:
            cleaned[key] = val
    return cleaned


class ElevenLabsProxyService:
    """Forwards exact 1:1 ElevenLabs Music & TTS payloads while injecting server-side API credentials."""

    def __init__(
        self,
        *,
        api_key: str | None,
        http_client: httpx.AsyncClient,
        base_url: str = DEFAULT_ELEVENLABS_BASE_URL,
    ) -> None:
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._http_client = http_client
        self._base_url = base_url.rstrip("/")

    def _resolve_api_key(self, incoming_xi_api_key: str | None) -> str:
        if self._api_key:
            return self._api_key
        if incoming_xi_api_key and incoming_xi_api_key.strip():
            return incoming_xi_api_key.strip()
        raise GenerationError(
            ErrorCode.PROVIDER_NOT_CONFIGURED,
            "ElevenLabs API key is not configured on the backend (set ELEVENLABS_API_KEY or pass xi-api-key header).",
            http_status=503,
            provider="elevenlabs",
        )

    async def proxy_post(
        self,
        upstream_path: str,
        *,
        json_body: dict[str, Any],
        query_params: dict[str, Any] | None = None,
        incoming_xi_api_key: str | None = None,
        stream_response: bool = True,
    ) -> Response:
        """Forward a POST request to `https://api.elevenlabs.io/{upstream_path}` and stream or return the response."""
        api_key = self._resolve_api_key(incoming_xi_api_key)
        url = f"{self._base_url}/{upstream_path.lstrip('/')}"
        params = _clean_query_params(query_params or {})

        upstream_request = self._http_client.build_request(
            "POST",
            url,
            params=params,
            json=json_body,
            headers={
                "xi-api-key": api_key,
                "content-type": "application/json",
            },
        )

        try:
            upstream_resp = await self._http_client.send(
                upstream_request,
                stream=stream_response,
            )
        except httpx.TimeoutException as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_TIMEOUT,
                f"ElevenLabs upstream request timed out: {exc}",
                http_status=504,
                retryable=True,
                provider="elevenlabs",
            ) from exc
        except httpx.HTTPError as exc:
            raise GenerationError(
                ErrorCode.PROVIDER_ERROR,
                f"ElevenLabs upstream transport error: {exc}",
                http_status=502,
                retryable=True,
                provider="elevenlabs",
            ) from exc

        content_type = upstream_resp.headers.get("content-type", "application/octet-stream")
        passthrough_headers = _extract_passthrough_headers(upstream_resp.headers)

        # Buffer non-streaming responses or upstream HTTP error payloads (4xx / 5xx)
        if not stream_response or upstream_resp.status_code >= 400:
            try:
                raw_bytes = await upstream_resp.aread()
            finally:
                await upstream_resp.aclose()
            return Response(
                content=raw_bytes,
                status_code=upstream_resp.status_code,
                media_type=content_type,
                headers=passthrough_headers,
            )

        return StreamingResponse(
            upstream_resp.aiter_bytes(),
            status_code=upstream_resp.status_code,
            media_type=content_type,
            headers=passthrough_headers,
            background=BackgroundTask(upstream_resp.aclose),
        )
