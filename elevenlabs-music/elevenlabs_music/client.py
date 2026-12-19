"""Reusable ElevenLabs Music API client for composing video background music."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

from dotenv import load_dotenv
from elevenlabs import CompositionPlan, ElevenLabs, GenerationChunkInput
from elevenlabs.core.api_error import ApiError

DEFAULT_MODEL_ID = "music_v2_5"
MIN_CHUNK_DURATION_MS = 3_000
MAX_CHUNK_DURATION_MS = 120_000
MIN_TOTAL_DURATION_MS = 3_000
MAX_TOTAL_DURATION_MS = 600_000
MAX_CHUNKS = 30
MAX_STYLES_PER_CHUNK = 50
MAX_PROMPT_CHARS = 4_100


class MusicCompositionError(RuntimeError):
    """Raised when the ElevenLabs Music API rejects a request or returns an error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_status: str | None = None,
        prompt_suggestion: str | None = None,
        composition_plan_suggestion: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_status = error_status
        self.prompt_suggestion = prompt_suggestion
        self.composition_plan_suggestion = composition_plan_suggestion


@dataclass
class SectionSpec:
    """High-level definition of a single section (chunk) in a composition plan."""

    name: str
    duration_ms: int
    positive_styles: list[str]
    negative_styles: list[str] = field(default_factory=list)
    lyrics: str = ""
    context_adherence: Literal["low", "medium", "high"] = "high"
    instrumental: bool = False

    def to_chunk_input(self, *, force_instrumental: bool = False) -> GenerationChunkInput:
        """Convert this section spec into an ElevenLabs SDK GenerationChunkInput."""
        header = self.name.strip()
        if not header:
            raise ValueError("Section name must not be empty.")
        if not (header.startswith("[") and header.endswith("]")):
            header = f"[{header}]"

        lyrics_body = self.lyrics.strip()
        text = f"{header}\n{lyrics_body}" if lyrics_body else header

        negative = list(self.negative_styles)
        if self.instrumental or force_instrumental:
            existing_lower = {style.lower() for style in negative}
            for tag in ("vocals", "lyrics", "singing"):
                if tag not in existing_lower:
                    negative.append(tag)
                    existing_lower.add(tag)

        return GenerationChunkInput(
            text=text,
            duration_ms=self.duration_ms,
            positive_styles=list(self.positive_styles),
            negative_styles=negative,
            context_adherence=self.context_adherence,
        )


def build_composition_plan(
    sections: Sequence[SectionSpec | dict[str, Any]],
    *,
    instrumental: bool = False,
) -> CompositionPlan:
    """Build and validate a CompositionPlan from SectionSpec objects or dicts."""
    if not sections:
        raise ValueError("A composition plan must contain at least one section.")

    chunks: list[GenerationChunkInput] = []
    for item in sections:
        if isinstance(item, SectionSpec):
            chunks.append(item.to_chunk_input(force_instrumental=instrumental))
        elif isinstance(item, dict):
            if "text" in item:
                chunk_data = dict(item)
                if instrumental:
                    neg = list(chunk_data.get("negative_styles") or [])
                    existing = {s.lower() for s in neg}
                    for tag in ("vocals", "lyrics", "singing"):
                        if tag not in existing:
                            neg.append(tag)
                            existing.add(tag)
                    chunk_data["negative_styles"] = neg
                chunks.append(GenerationChunkInput(**chunk_data))
            else:
                spec = SectionSpec(**item)
                chunks.append(spec.to_chunk_input(force_instrumental=instrumental))
        else:
            raise TypeError(f"Unsupported section type: {type(item).__name__}")

    plan = CompositionPlan(chunks=chunks)
    validate_composition_plan(plan)
    return plan


def validate_composition_plan(plan: CompositionPlan) -> None:
    """Validate chunk counts, durations, and styles against ElevenLabs Music v2.5 limits."""
    chunks = plan.chunks
    if not chunks:
        raise ValueError("Composition plan must include at least 1 chunk.")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(
            f"Composition plan has {len(chunks)} chunks; maximum allowed is {MAX_CHUNKS}."
        )

    total_ms = 0
    for idx, chunk in enumerate(chunks, start=1):
        duration_ms = getattr(chunk, "duration_ms", None)
        if duration_ms is not None:
            if not (MIN_CHUNK_DURATION_MS <= duration_ms <= MAX_CHUNK_DURATION_MS):
                raise ValueError(
                    f"Chunk {idx} duration_ms={duration_ms} is out of range "
                    f"({MIN_CHUNK_DURATION_MS}..{MAX_CHUNK_DURATION_MS} ms)."
                )
            total_ms += duration_ms

        positive = getattr(chunk, "positive_styles", None)
        if positive is not None:
            if len(positive) == 0:
                raise ValueError(f"Chunk {idx} must include at least one positive style.")
            if len(positive) > MAX_STYLES_PER_CHUNK:
                raise ValueError(
                    f"Chunk {idx} has {len(positive)} positive_styles; "
                    f"maximum allowed is {MAX_STYLES_PER_CHUNK}."
                )

        negative = getattr(chunk, "negative_styles", None)
        if negative is not None and len(negative) > MAX_STYLES_PER_CHUNK:
            raise ValueError(
                f"Chunk {idx} has {len(negative)} negative_styles; "
                f"maximum allowed is {MAX_STYLES_PER_CHUNK}."
            )

    if total_ms and not (MIN_TOTAL_DURATION_MS <= total_ms <= MAX_TOTAL_DURATION_MS):
        raise ValueError(
            f"Total composition duration {total_ms} ms is out of range "
            f"({MIN_TOTAL_DURATION_MS}..{MAX_TOTAL_DURATION_MS} ms)."
        )


def save_composition_plan(plan: CompositionPlan, path: str | Path) -> Path:
    """Serialize a CompositionPlan to a formatted JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = plan.model_dump(exclude_none=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return target


def load_composition_plan(path: str | Path) -> CompositionPlan:
    """Load and validate a CompositionPlan from a JSON file."""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    plan = CompositionPlan.model_validate(raw)
    validate_composition_plan(plan)
    return plan


def _validate_duration_ms(duration_ms: int | None) -> None:
    if duration_ms is not None and not (
        MIN_TOTAL_DURATION_MS <= duration_ms <= MAX_TOTAL_DURATION_MS
    ):
        raise ValueError(
            f"duration_ms={duration_ms} must be between "
            f"{MIN_TOTAL_DURATION_MS} and {MAX_TOTAL_DURATION_MS} ms."
        )


def _validate_prompt(prompt: str) -> None:
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Prompt length ({len(prompt)} chars) exceeds limit of {MAX_PROMPT_CHARS} chars."
        )


def _write_audio_stream(audio_stream: Iterator[bytes], output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        for chunk in audio_stream:
            if chunk:
                handle.write(chunk)
    return target


def _handle_api_error(exc: ApiError) -> MusicCompositionError:
    body = exc.body if isinstance(exc.body, dict) else {}
    detail = body.get("detail") if isinstance(body.get("detail"), dict) else {}
    error_status = detail.get("status")
    data = detail.get("data") if isinstance(detail.get("data"), dict) else {}
    prompt_suggestion = data.get("prompt_suggestion")
    plan_suggestion = data.get("composition_plan_suggestion")

    if error_status == "bad_prompt":
        msg = "ElevenLabs rejected the prompt (e.g. copyrighted reference or policy restriction)."
        if prompt_suggestion:
            msg += f" Suggested prompt: {prompt_suggestion}"
    elif error_status == "bad_composition_plan":
        msg = "ElevenLabs rejected the composition plan (e.g. copyrighted style or lyrics)."
        if plan_suggestion:
            msg += " A suggested replacement composition plan was returned in error.composition_plan_suggestion."
    else:
        msg = detail.get("message") or str(exc)

    return MusicCompositionError(
        msg,
        status_code=exc.status_code,
        error_status=error_status,
        prompt_suggestion=prompt_suggestion,
        composition_plan_suggestion=plan_suggestion,
    )


class VideoMusicComposer:
    """Client for creating composition plans and composing video background music."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        client: ElevenLabs | None = None,
    ) -> None:
        self.model_id = model_id
        if client is not None:
            self.client = client
            return

        if api_key is None:
            load_dotenv()
            api_key = os.getenv("ELEVENLABS_API_KEY")

        if not api_key:
            raise ValueError(
                "Missing ElevenLabs API key. Set ELEVENLABS_API_KEY in your environment "
                "or .env file, or pass api_key=... to VideoMusicComposer."
            )

        self.client = ElevenLabs(api_key=api_key)

    def create_plan(
        self,
        prompt: str,
        *,
        duration_ms: int | None = None,
        source_plan: CompositionPlan | None = None,
        model_id: str | None = None,
    ) -> CompositionPlan:
        """Generate a structured CompositionPlan from a prompt (costs 0 credits)."""
        _validate_prompt(prompt)
        _validate_duration_ms(duration_ms)

        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "model_id": model_id or self.model_id,
        }
        if duration_ms is not None:
            kwargs["music_length_ms"] = duration_ms
        if source_plan is not None:
            validate_composition_plan(source_plan)
            kwargs["source_composition_plan"] = source_plan

        try:
            plan = self.client.music.composition_plan.create(**kwargs)
        except ApiError as exc:
            raise _handle_api_error(exc) from exc

        if not isinstance(plan, CompositionPlan):
            raise MusicCompositionError(
                f"Expected a chunk-based CompositionPlan (music_v2/music_v2_5), "
                f"got {type(plan).__name__}."
            )
        return plan

    def compose_from_plan(
        self,
        plan: CompositionPlan | str | Path | dict[str, Any],
        output_path: str | Path,
        *,
        model_id: str | None = None,
        output_format: str = "auto",
        seed: int | None = None,
        sign_with_c2pa: bool = False,
    ) -> Path:
        """Compose a background music track from a CompositionPlan and save it to disk."""
        resolved_plan = self._resolve_plan(plan)
        validate_composition_plan(resolved_plan)

        kwargs: dict[str, Any] = {
            "composition_plan": resolved_plan,
            "model_id": model_id or self.model_id,
            "output_format": output_format,
            "sign_with_c_2_pa": sign_with_c2pa,
        }
        if seed is not None:
            kwargs["seed"] = seed

        try:
            audio_stream = self.client.music.compose(**kwargs)
            return _write_audio_stream(audio_stream, output_path)
        except ApiError as exc:
            raise _handle_api_error(exc) from exc

    def compose_from_prompt(
        self,
        prompt: str,
        output_path: str | Path,
        *,
        duration_ms: int | None = None,
        force_instrumental: bool = True,
        model_id: str | None = None,
        output_format: str = "auto",
        sign_with_c2pa: bool = False,
    ) -> Path:
        """Compose a background music track directly from a text prompt and save it to disk."""
        _validate_prompt(prompt)
        _validate_duration_ms(duration_ms)

        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "force_instrumental": force_instrumental,
            "model_id": model_id or self.model_id,
            "output_format": output_format,
            "sign_with_c_2_pa": sign_with_c2pa,
        }
        if duration_ms is not None:
            kwargs["music_length_ms"] = duration_ms

        try:
            audio_stream = self.client.music.compose(**kwargs)
            return _write_audio_stream(audio_stream, output_path)
        except ApiError as exc:
            raise _handle_api_error(exc) from exc

    @staticmethod
    def _resolve_plan(
        plan: CompositionPlan | str | Path | dict[str, Any],
    ) -> CompositionPlan:
        if isinstance(plan, CompositionPlan):
            return plan
        if isinstance(plan, (str, Path)):
            return load_composition_plan(plan)
        if isinstance(plan, dict):
            return CompositionPlan.model_validate(plan)
        raise TypeError(f"Unsupported composition plan type: {type(plan).__name__}")
