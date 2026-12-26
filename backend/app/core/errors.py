"""Normalized error contract, Pydantic OpenAPI error schemas, and reusable route response maps."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(str, Enum):
    VALIDATION_ERROR = "VALIDATION_ERROR"
    POLICY_REJECTED = "POLICY_REJECTED"
    RATE_LIMITED = "RATE_LIMITED"
    INSUFFICIENT_CREDITS = "INSUFFICIENT_CREDITS"
    PROVIDER_NOT_CONFIGURED = "PROVIDER_NOT_CONFIGURED"
    PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"


class ErrorDetailDTO(BaseModel):
    """Structured error object returned across all media generation modules."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "code": "POLICY_REJECTED",
                "message": "Prompt rejected by ElevenLabs (e.g. copyrighted reference or policy restriction).",
                "retryable": False,
                "provider": "elevenlabs",
                "suggestion": "An epic orchestral rock instrumental with dramatic tempo changes",
                "details": {"provider_status": "bad_prompt"},
            }
        }
    )

    code: ErrorCode = Field(..., description="Machine-readable normalized error code.")
    message: str = Field(..., description="Safe human-readable explanation of the error.")
    retryable: bool = Field(
        default=False,
        description="True when retrying the same request after backoff may succeed.",
    )
    provider: str | None = Field(
        default=None,
        description="Upstream provider identifier when the error originated from a model vendor.",
    )
    suggestion: Any = Field(
        default=None,
        description="Optional compliant prompt string or replacement CompositionPlanDTO.",
    )
    details: dict[str, Any] | None = Field(
        default=None,
        description="Additional structured context (e.g. required vs available credits).",
    )


class ErrorResponseDTO(BaseModel):
    """Top-level HTTP error envelope returned by the API."""

    error: ErrorDetailDTO


class GenerationError(Exception):
    """Standardized error raised by providers, services, and jobs."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        http_status: int = 400,
        retryable: bool = False,
        provider: str | None = None,
        suggestion: Any = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.retryable = retryable
        self.provider = provider
        self.suggestion = suggestion
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.provider is not None:
            payload["provider"] = self.provider
        if self.suggestion is not None:
            payload["suggestion"] = self.suggestion
        if self.details:
            payload["details"] = self.details
        return payload


# ── Reusable FastAPI OpenAPI Error Response Specs ───────────────────────────

ERROR_400_VALIDATION: dict[int | str, dict[str, Any]] = {
    400: {
        "model": ErrorResponseDTO,
        "description": "Invalid provider, malformed parameter, or domain validation failure.",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "VALIDATION_ERROR",
                        "message": "Unknown image provider 'midjourney'. Available: ['nano_banana', 'openai'].",
                        "retryable": False,
                    }
                }
            }
        },
    }
}

ERROR_402_CREDITS: dict[int | str, dict[str, Any]] = {
    402: {
        "model": ErrorResponseDTO,
        "description": "Insufficient user credits (or upstream provider account quota exhausted).",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "INSUFFICIENT_CREDITS",
                        "message": "Insufficient credits: need 50, available 10.",
                        "retryable": False,
                        "details": {"required": 50, "available": 10},
                    }
                }
            }
        },
    }
}

ERROR_404_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {
        "model": ErrorResponseDTO,
        "description": "Requested job, media asset, or upstream voice ID was not found for this user.",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "NOT_FOUND",
                        "message": "Asset 'ast_9f31c0a2b4e1' was not found.",
                        "retryable": False,
                    }
                }
            }
        },
    }
}

ERROR_422_POLICY_OR_SCHEMA: dict[int | str, dict[str, Any]] = {
    422: {
        "model": ErrorResponseDTO,
        "description": "Request payload failed schema validation or was rejected by content/copyright policy.",
        "content": {
            "application/json": {
                "examples": {
                    "policy_rejected_with_suggestion": {
                        "summary": "Copyright / safety rejection with suggested replacement prompt",
                        "value": {
                            "error": {
                                "code": "POLICY_REJECTED",
                                "message": "Prompt rejected by ElevenLabs (e.g. copyrighted reference or policy restriction).",
                                "retryable": False,
                                "provider": "elevenlabs",
                                "suggestion": "An epic rock ballad with dramatic tempo changes and operatic harmonies.",
                                "details": {"provider_status": "bad_prompt"},
                            }
                        },
                    },
                    "safety_filter_blocked": {
                        "summary": "Image/video safety filter block",
                        "value": {
                            "error": {
                                "code": "POLICY_REJECTED",
                                "message": "Image prompt was blocked by Gemini safety filters.",
                                "retryable": False,
                                "provider": "nano_banana",
                            }
                        },
                    },
                }
            }
        },
    }
}

ERROR_429_RATE_LIMITED: dict[int | str, dict[str, Any]] = {
    429: {
        "model": ErrorResponseDTO,
        "description": "Upstream AI provider rate or concurrency limit reached.",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "RATE_LIMITED",
                        "message": "ElevenLabs rate limit reached. Please retry shortly.",
                        "retryable": True,
                        "provider": "elevenlabs",
                    }
                }
            }
        },
    }
}

ERROR_502_503_504_UPSTREAM: dict[int | str, dict[str, Any]] = {
    502: {
        "model": ErrorResponseDTO,
        "description": "Upstream AI provider returned an unexpected error.",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "PROVIDER_ERROR",
                        "message": "Upstream provider returned HTTP 502.",
                        "retryable": True,
                        "provider": "elevenlabs",
                    }
                }
            }
        },
    },
    503: {
        "model": ErrorResponseDTO,
        "description": "Selected AI provider API key is not configured on the backend.",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "PROVIDER_NOT_CONFIGURED",
                        "message": "ElevenLabs API key is not configured on the backend (set ELEVENLABS_API_KEY).",
                        "retryable": False,
                        "provider": "elevenlabs",
                    }
                }
            }
        },
    },
    504: {
        "model": ErrorResponseDTO,
        "description": "Upstream AI generation or long-running operation timed out.",
        "content": {
            "application/json": {
                "example": {
                    "error": {
                        "code": "PROVIDER_TIMEOUT",
                        "message": "Veo operation 'models/veo-3.0-generate-001/operations/op-42' timed out after 360s.",
                        "retryable": True,
                        "provider": "veo",
                    }
                }
            }
        },
    },
}

SYNC_PROVIDER_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    **ERROR_400_VALIDATION,
    **ERROR_422_POLICY_OR_SCHEMA,
    **ERROR_429_RATE_LIMITED,
    **ERROR_502_503_504_UPSTREAM,
}

ASYNC_JOB_ENQUEUE_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    **ERROR_400_VALIDATION,
    **ERROR_402_CREDITS,
    **ERROR_422_POLICY_OR_SCHEMA,
}
