"""Unified async generation job manager with per-modality concurrency and idempotency."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Awaitable, Callable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.assets import MediaAsset
from app.core.billing import CreditLedger
from app.core.errors import ErrorCode, GenerationError
from app.core.telemetry import job_id_var

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Modality(str, Enum):
    IMAGE = "image"
    MUSIC = "music"
    SPEECH = "speech"
    VIDEO = "video"
    PRODUCTION = "production"


class GenerationJob(BaseModel):
    """Unified job status model polled by every screen on the webapp."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "job_4e82a109bc31",
                "project_id": "launch-trailer",
                "user_id": "dev-user",
                "modality": "speech",
                "provider": "elevenlabs",
                "model_id": "eleven_v4",
                "status": "completed",
                "credits_reserved": 2,
                "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                "asset_id": "ast_7c41d9e02b1f",
                "asset_url": "/api/v1/assets/ast_7c41d9e02b1f/content",
                "error": None,
                "metadata": {},
                "created_at": "2026-12-26T18:00:00Z",
                "updated_at": "2026-12-26T18:00:02Z",
            }
        }
    )

    id: str = Field(default_factory=lambda: f"job_{uuid4().hex[:12]}")
    project_id: str
    user_id: str
    modality: Modality
    provider: str
    model_id: str
    status: JobStatus = JobStatus.QUEUED
    credits_reserved: int = 0
    idempotency_key: str | None = None
    asset_id: str | None = None
    asset_url: str | None = None
    error: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


JobWorkFn = Callable[[], Awaitable[MediaAsset]]


class JobManager:
    """In-process async job manager with separate per-modality concurrency queues.

    In production, swap the dispatch method to push tasks to Celery / Cloud Tasks / BullMQ
    while preserving the exact GenerationJob API contract.
    """

    def __init__(
        self,
        *,
        credits: CreditLedger,
        concurrency_limits: dict[Modality, int] | None = None,
    ) -> None:
        self._credits = credits
        default_limits = {
            Modality.IMAGE: 4,
            Modality.MUSIC: 2,
            Modality.SPEECH: 4,
            Modality.VIDEO: 1,
            Modality.PRODUCTION: 2,
        }
        if concurrency_limits:
            default_limits.update(concurrency_limits)
        self._semaphores: dict[Modality, asyncio.Semaphore] = {
            modality: asyncio.Semaphore(max(1, limit))
            for modality, limit in default_limits.items()
        }
        self._jobs: dict[str, GenerationJob] = {}
        self._idempotency_index: dict[tuple[str, str, Modality, str], str] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def enqueue(
        self,
        *,
        project_id: str,
        user_id: str,
        modality: Modality,
        provider: str,
        model_id: str,
        credit_cost: int,
        work_fn: JobWorkFn,
        idempotency_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GenerationJob:
        """Reserve credits, register a job, and schedule background execution."""
        if idempotency_key:
            key = (user_id, project_id, modality, idempotency_key)
            existing_id = self._idempotency_index.get(key)
            if existing_id is not None and existing_id in self._jobs:
                return self._jobs[existing_id]

        job = GenerationJob(
            project_id=project_id,
            user_id=user_id,
            modality=modality,
            provider=provider,
            model_id=model_id,
            credits_reserved=credit_cost,
            idempotency_key=idempotency_key,
            metadata=metadata if metadata is not None else {},
        )

        # Reserve credits before scheduling so insufficient balance fails fast with 402
        self._credits.reserve(user_id, job.id, credit_cost)

        self._jobs[job.id] = job
        if idempotency_key:
            self._idempotency_index[(user_id, project_id, modality, idempotency_key)] = job.id

        task = asyncio.create_task(self._run_job(job, work_fn), name=f"gen-{job.id}")
        self._tasks[job.id] = task
        task.add_done_callback(lambda _t, jid=job.id: self._tasks.pop(jid, None))
        return job

    async def _run_job(self, job: GenerationJob, work_fn: JobWorkFn) -> None:
        token = job_id_var.set(job.id)
        semaphore = self._semaphores[job.modality]
        try:
            async with semaphore:
                job.status = JobStatus.PROCESSING
                job.updated_at = datetime.now(timezone.utc)
                try:
                    asset = await work_fn()
                    job.status = JobStatus.COMPLETED
                    job.asset_id = asset.id
                    job.asset_url = asset.download_url
                    self._credits.commit(job.id)
                except GenerationError as exc:
                    logger.warning("Job %s failed (%s): %s", job.id, exc.code.value, exc.message)
                    job.status = JobStatus.FAILED
                    job.error = exc.to_dict()
                    self._credits.refund(job.id)
                except Exception as exc:  # pragma: no cover - defensive fallback
                    logger.exception("Unexpected error in job %s", job.id)
                    job.status = JobStatus.FAILED
                    job.error = GenerationError(
                        ErrorCode.PROVIDER_ERROR,
                        f"Unexpected generation failure: {exc}",
                        http_status=500,
                        retryable=True,
                        provider=job.provider,
                    ).to_dict()
                    self._credits.refund(job.id)
                finally:
                    job.updated_at = datetime.now(timezone.utc)
        finally:
            job_id_var.reset(token)

    def get(self, job_id: str, *, user_id: str) -> GenerationJob:
        job = self._jobs.get(job_id)
        if job is None or job.user_id != user_id:
            raise GenerationError(
                ErrorCode.NOT_FOUND,
                f"Job '{job_id}' was not found.",
                http_status=404,
            )
        return job

    def list_for_project(
        self,
        project_id: str,
        *,
        user_id: str,
        modality: Modality | None = None,
    ) -> list[GenerationJob]:
        items = [
            job
            for job in self._jobs.values()
            if job.project_id == project_id
            and job.user_id == user_id
            and (modality is None or job.modality == modality)
        ]
        items.sort(key=lambda item: item.created_at, reverse=True)
        return items

    async def wait_for_job(self, job_id: str, *, timeout: float = 5.0) -> GenerationJob:
        """Await completion of an in-flight job (useful in tests and graceful shutdown)."""
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        return self._jobs[job_id]

    async def shutdown(self) -> None:
        pending = list(self._tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
