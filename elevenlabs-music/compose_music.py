#!/usr/bin/env python3
"""CLI for composing video background music with the ElevenLabs Music API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from elevenlabs_music import (
    DEFAULT_MODEL_ID,
    MusicCompositionError,
    VideoMusicComposer,
    load_composition_plan,
    save_composition_plan,
)


def _seconds_to_ms(seconds: float | None) -> int | None:
    if seconds is None:
        return None
    return int(round(seconds * 1000))


def _print_plan_summary(plan_path: Path) -> None:
    plan = load_composition_plan(plan_path)
    total_ms = sum(getattr(chunk, "duration_ms", 0) or 0 for chunk in plan.chunks)
    print(f"Plan: {plan_path} ({len(plan.chunks)} sections, {total_ms / 1000:.1f}s total)")
    for idx, chunk in enumerate(plan.chunks, start=1):
        first_line = getattr(chunk, "text", "").splitlines()[0] if getattr(chunk, "text", "") else f"Chunk {idx}"
        duration_s = (getattr(chunk, "duration_ms", 0) or 0) / 1000
        styles = ", ".join((getattr(chunk, "positive_styles", None) or [])[:4])
        print(f"  {idx}. {first_line} ({duration_s:.1f}s) — {styles}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compose background music for videos using the ElevenLabs Music API.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # plan subcommand
    plan_parser = subparsers.add_parser(
        "plan",
        help="Generate an editable composition plan JSON from a text prompt (0 credits).",
    )
    plan_parser.add_argument("--prompt", required=True, help="Description of the desired background music.")
    plan_parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Target track length in seconds (3 to 600).",
    )
    plan_parser.add_argument(
        "--source-plan",
        type=Path,
        default=None,
        help="Optional existing plan JSON to refine.",
    )
    plan_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"ElevenLabs Music model ID (default: {DEFAULT_MODEL_ID}).",
    )
    plan_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output/plan.json"),
        help="Where to write the composition plan JSON (default: output/plan.json).",
    )

    # compose subcommand
    compose_parser = subparsers.add_parser(
        "compose",
        help="Compose an audio track from a composition plan JSON or a text prompt.",
    )
    source_group = compose_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--plan",
        type=Path,
        help="Path to a composition plan JSON file (e.g. examples/cinematic_video_plan.json).",
    )
    source_group.add_argument(
        "--prompt",
        help="Quick text prompt (for single-step composition without a plan file).",
    )
    compose_parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Target track length in seconds (only used with --prompt; 3 to 600).",
    )
    compose_parser.add_argument(
        "--allow-vocals",
        action="store_true",
        help="Allow vocals when using --prompt (instrumental is forced by default for video beds).",
    )
    compose_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed (only supported with --plan).",
    )
    compose_parser.add_argument(
        "--format",
        dest="output_format",
        default="auto",
        help="Audio output format, e.g. auto, mp3_48000_192, mp3_48000_320, pcm_48000 (default: auto).",
    )
    compose_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"ElevenLabs Music model ID (default: {DEFAULT_MODEL_ID}).",
    )
    compose_parser.add_argument(
        "--c2pa",
        action="store_true",
        help="Sign generated MP3 with C2PA provenance metadata.",
    )
    compose_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output/background_music.mp3"),
        help="Output audio file path (default: output/background_music.mp3).",
    )

    # validate subcommand
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate a local composition plan JSON and display its section breakdown.",
    )
    validate_parser.add_argument("plan_path", type=Path, help="Path to a composition plan JSON file.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate":
            _print_plan_summary(args.plan_path)
            print("Validation passed.")
            return 0

        composer = VideoMusicComposer(model_id=args.model)

        if args.command == "plan":
            source = load_composition_plan(args.source_plan) if args.source_plan else None
            plan = composer.create_plan(
                prompt=args.prompt,
                duration_ms=_seconds_to_ms(args.duration_sec),
                source_plan=source,
            )
            saved = save_composition_plan(plan, args.output)
            _print_plan_summary(saved)
            print(f"\nSaved plan to {saved}. Edit it if desired, then run:")
            print(f"  python compose_music.py compose --plan {saved} --output output/track.mp3")
            return 0

        if args.command == "compose":
            if args.plan is not None:
                if args.duration_sec is not None:
                    parser.error("--duration-sec cannot be used with --plan (edit chunk durations in the plan instead).")
                out = composer.compose_from_plan(
                    args.plan,
                    args.output,
                    output_format=args.output_format,
                    seed=args.seed,
                    sign_with_c2pa=args.c2pa,
                )
            else:
                if args.seed is not None:
                    parser.error("--seed is only supported with --plan, not --prompt.")
                out = composer.compose_from_prompt(
                    args.prompt,
                    args.output,
                    duration_ms=_seconds_to_ms(args.duration_sec),
                    force_instrumental=not args.allow_vocals,
                    output_format=args.output_format,
                    sign_with_c2pa=args.c2pa,
                )
            size_kb = out.stat().st_size / 1024
            print(f"Composed audio saved to {out} ({size_kb:.1f} KB)")
            return 0

    except (ValueError, MusicCompositionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
