"""Inbound API request/response and outbound provider HTTP logging with secret redaction."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

telemetry_logger = logging.getLogger("atelier.telemetry")
if not telemetry_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    telemetry_logger.addHandler(_handler)
    telemetry_logger.setLevel(logging.INFO)
    telemetry_logger.propagate = False

request_id_var: ContextVar[str | None] = ContextVar("atelier_request_id", default=None)
job_id_var: ContextVar[str | None] = ContextVar("atelier_job_id", default=None)
debug_log_var: ContextVar[bool] = ContextVar("atelier_debug_log", default=False)

_SENSITIVE_HEADERS = {
    "authorization",
    "xi-api-key",
    "x-goog-api-key",
    "api-key",
    "x-api-key",
    "cookie",
    "set-cookie",
}
_SENSITIVE_QUERY_KEYS = {"key", "api_key", "apikey", "token", "access_token"}
_BASE64_FIELD_NAMES = {"b64_json", "bytesBase64Encoded", "data"}
_INTERESTING_HEADERS = {
    "content-type",
    "x-user-id",
    "idempotency-key",
    "x-debug-log",
    "x-request-id",
    "song-id",
    "request-id",
    "history-item-id",
    "character-cost",
}


def redact_headers(headers: Any, *, keep_only_interesting: bool = False) -> dict[str, str]:
    """Return a copy of HTTP headers with API keys, bearer tokens, and cookies masked."""
    sanitized: dict[str, str] = {}
    items = headers.items() if hasattr(headers, "items") else headers
    for raw_k, raw_v in items:
        key_str = str(raw_k)
        lower_k = key_str.lower()
        if lower_k in _SENSITIVE_HEADERS:
            val = str(raw_v)
            hint = f"{val[:4]}...***" if len(val) > 8 else "***redacted***"
            sanitized[lower_k] = hint
        elif not keep_only_interesting or lower_k in _INTERESTING_HEADERS:
            sanitized[lower_k] = str(raw_v)
    return sanitized


def sanitize_url(raw_url: str) -> str:
    """Mask sensitive query string parameters (e.g. ?key=...) in logged URLs."""
    parts = urlsplit(raw_url)
    if not parts.query:
        return raw_url
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    cleaned = [
        (k, "***redacted***" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
        for k, v in pairs
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(cleaned), parts.fragment))


def sanitize_payload(value: Any, *, max_str_len: int = 400, key_name: str | None = None) -> Any:
    """Truncate large base64 blobs and long text fields so logs remain readable and compact."""
    if isinstance(value, dict):
        return {
            str(k): sanitize_payload(v, max_str_len=max_str_len, key_name=str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        if len(value) > 25:
            head = [sanitize_payload(item, max_str_len=max_str_len) for item in value[:25]]
            head.append(f"<... {len(value) - 25} more items>")
            return head
        return [sanitize_payload(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, str):
        if key_name in _BASE64_FIELD_NAMES and len(value) > 80:
            return f"<base64 redacted, {len(value)} chars>"
        if len(value) > max_str_len:
            return f"{value[:max_str_len]}... <truncated {len(value)} chars total>"
        return value
    return value


def parse_and_sanitize_bytes(raw: bytes | None, content_type: str) -> Any:
    """Parse JSON bytes into a sanitized object, or summarize binary/non-JSON payloads."""
    if not raw:
        return None
    ct = (content_type or "").lower()
    if "json" in ct or raw[:1] in {b"{", b"["}:
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return sanitize_payload(parsed)
        except Exception:
            pass
    if ct.startswith(("audio/", "video/", "image/", "application/octet-stream")):
        return f"<binary {ct or 'payload'}, {len(raw)} bytes>"
    try:
        text = raw.decode("utf-8")
        return sanitize_payload(text)
    except UnicodeDecodeError:
        return f"<binary payload, {len(raw)} bytes>"


class TelemetryLogEntry(BaseModel):
    """Single structured log record for inbound API or outbound provider calls."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "log_3b82d1a90c",
                "timestamp": "2026-12-26T18:00:01Z",
                "direction": "outbound_provider",
                "provider": "elevenlabs_speech",
                "method": "POST",
                "url": "https://api.elevenlabs.io/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb",
                "status_code": 200,
                "duration_ms": 842.5,
                "request_id": "req_8f14e45fce",
                "job_id": "job_4e82a109bc31",
                "request_headers": {"xi-api-key": "xi-s...***", "content-type": "application/json"},
                "request_body": {
                    "text": "[warm, measured] Every great video starts with a clear story.",
                    "model_id": "eleven_v4",
                },
                "response_headers": {"content-type": "audio/mpeg", "request-id": "el_req_99a1"},
                "response_body": "<binary stream audio/mpeg, 184320 bytes>",
                "error": None,
            }
        }
    )

    id: str = Field(default_factory=lambda: f"log_{uuid4().hex[:10]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    direction: Literal["inbound_api", "outbound_provider"]
    provider: str | None = None
    method: str
    url: str
    status_code: int | None = None
    duration_ms: float
    request_id: str | None = None
    job_id: str | None = None
    request_headers: dict[str, str] = Field(default_factory=dict)
    request_body: Any = None
    response_headers: dict[str, str] = Field(default_factory=dict)
    response_body: Any = None
    error: str | None = None


class LoggingConfigDTO(BaseModel):
    """Runtime toggle state for inbound API and outbound provider logging."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "log_api_requests": True,
                "log_outbound_providers": True,
            }
        }
    )

    log_api_requests: bool
    log_outbound_providers: bool


class TelemetryLogStore:
    """Thread/async-safe bounded ring buffer + runtime toggle state for telemetry logs."""

    def __init__(
        self,
        *,
        log_api_requests: bool = False,
        log_outbound_providers: bool = True,
        max_entries: int = 150,
    ) -> None:
        self.log_api_requests = log_api_requests
        self.log_outbound_providers = log_outbound_providers
        self._entries: deque[TelemetryLogEntry] = deque(maxlen=max_entries)

    def should_log_inbound(self) -> bool:
        return self.log_api_requests or debug_log_var.get()

    def should_log_outbound(self) -> bool:
        return self.log_outbound_providers or debug_log_var.get()

    def get_config(self) -> LoggingConfigDTO:
        return LoggingConfigDTO(
            log_api_requests=self.log_api_requests,
            log_outbound_providers=self.log_outbound_providers,
        )

    def update_config(
        self,
        *,
        log_api_requests: bool | None = None,
        log_outbound_providers: bool | None = None,
    ) -> LoggingConfigDTO:
        if log_api_requests is not None:
            self.log_api_requests = log_api_requests
        if log_outbound_providers is not None:
            self.log_outbound_providers = log_outbound_providers
        return self.get_config()

    def record(self, entry: TelemetryLogEntry) -> None:
        self._entries.appendleft(entry)
        tag = (
            f"OUTBOUND [{entry.provider}]"
            if entry.direction == "outbound_provider"
            else "INBOUND [api]"
        )
        corr_parts = []
        if entry.request_id:
            corr_parts.append(f"req={entry.request_id}")
        if entry.job_id:
            corr_parts.append(f"job={entry.job_id}")
        corr = f" ({', '.join(corr_parts)})" if corr_parts else ""

        status_label = str(entry.status_code) if entry.status_code is not None else "ERR"
        summary = (
            f"{tag} {entry.method} {entry.url} -> {status_label} "
            f"in {entry.duration_ms:.1f}ms{corr}"
        )
        payload_preview = {
            "request": entry.request_body,
            "response": entry.response_body,
            **({"error": entry.error} if entry.error else {}),
        }
        telemetry_logger.info("%s | %s", summary, json.dumps(payload_preview, default=str))

    def list_entries(self, *, limit: int = 80) -> list[TelemetryLogEntry]:
        return list(self._entries)[: max(1, min(limit, 150))]

    def clear(self) -> None:
        self._entries.clear()


class _CountingAsyncByteStream(httpx.AsyncByteStream):
    """Wraps a streaming binary httpx response so byte count & latency log on close."""

    def __init__(
        self,
        inner: httpx.AsyncByteStream,
        on_complete: Any,
    ) -> None:
        self._inner = inner
        self._on_complete = on_complete
        self._byte_count = 0
        self._logged = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._inner:
                self._byte_count += len(chunk)
                yield chunk
        finally:
            if not self._logged:
                self._logged = True
                self._on_complete(self._byte_count)

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            if not self._logged:
                self._logged = True
                self._on_complete(self._byte_count)


class LoggingAsyncTransport(httpx.AsyncBaseTransport):
    """httpx AsyncBaseTransport wrapper that logs every outbound call to ElevenLabs, Google, or OpenAI."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        provider: str,
        store: TelemetryLogStore,
    ) -> None:
        self._inner = inner
        self._provider = provider
        self._store = store

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not self._store.should_log_outbound():
            return await self._inner.handle_async_request(request)

        req_id = request_id_var.get()
        job_id = job_id_var.get()
        safe_url = sanitize_url(str(request.url))
        req_headers = redact_headers(request.headers, keep_only_interesting=False)

        req_bytes: bytes | None = None
        try:
            await request.aread()
            req_bytes = request.content
        except Exception:
            req_bytes = None
        req_body = parse_and_sanitize_bytes(
            req_bytes,
            request.headers.get("content-type", ""),
        )

        started = time.perf_counter()
        try:
            response = await self._inner.handle_async_request(request)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._store.record(
                TelemetryLogEntry(
                    direction="outbound_provider",
                    provider=self._provider,
                    method=request.method,
                    url=safe_url,
                    status_code=None,
                    duration_ms=round(elapsed_ms, 2),
                    request_id=req_id,
                    job_id=job_id,
                    request_headers=req_headers,
                    request_body=req_body,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

        resp_ct = response.headers.get("content-type", "")
        resp_headers = redact_headers(response.headers, keep_only_interesting=True)
        is_json_or_error = "json" in resp_ct.lower() or response.status_code >= 400

        if is_json_or_error:
            chunks = [chunk async for chunk in response.stream]
            await response.stream.aclose()
            raw_resp = b"".join(chunks)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._store.record(
                TelemetryLogEntry(
                    direction="outbound_provider",
                    provider=self._provider,
                    method=request.method,
                    url=safe_url,
                    status_code=response.status_code,
                    duration_ms=round(elapsed_ms, 2),
                    request_id=req_id,
                    job_id=job_id,
                    request_headers=req_headers,
                    request_body=req_body,
                    response_headers=resp_headers,
                    response_body=parse_and_sanitize_bytes(raw_resp, resp_ct),
                )
            )
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                content=raw_resp,
                extensions=response.extensions,
                request=request,
            )

        # Streaming binary media (e.g. ElevenLabs audio stream or Veo MP4 download)
        def _on_stream_done(total_bytes: int) -> None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._store.record(
                TelemetryLogEntry(
                    direction="outbound_provider",
                    provider=self._provider,
                    method=request.method,
                    url=safe_url,
                    status_code=response.status_code,
                    duration_ms=round(elapsed_ms, 2),
                    request_id=req_id,
                    job_id=job_id,
                    request_headers=req_headers,
                    request_body=req_body,
                    response_headers=resp_headers,
                    response_body=f"<binary stream {resp_ct or 'unknown'}, {total_bytes} bytes>",
                )
            )

        wrapped_stream = _CountingAsyncByteStream(response.stream, _on_stream_done)
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=wrapped_stream,
            extensions=response.extensions,
            request=request,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def create_logged_http_client(
    *,
    provider: str,
    store: TelemetryLogStore,
    timeout: float = 120.0,
    follow_redirects: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient whose outbound requests/responses are logged via TelemetryLogStore."""
    base_transport = transport or httpx.AsyncHTTPTransport()
    logged_transport = LoggingAsyncTransport(
        base_transport,
        provider=provider,
        store=store,
    )
    return httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=follow_redirects,
        transport=logged_transport,
    )
