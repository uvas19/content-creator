"""Unit tests for elevenlabs_music client and compose_music CLI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from elevenlabs import CompositionPlan, GenerationChunkInput
from elevenlabs.core.api_error import ApiError

import compose_music
from elevenlabs_music import (
    DEFAULT_MODEL_ID,
    MusicCompositionError,
    SectionSpec,
    VideoMusicComposer,
    build_composition_plan,
    load_composition_plan,
    save_composition_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_plan() -> CompositionPlan:
    return build_composition_plan(
        [
            SectionSpec(
                name="Intro",
                duration_ms=10_000,
                positive_styles=["cinematic", "warm piano", "ambient pads", "80 BPM"],
                negative_styles=["heavy metal"],
            ),
            SectionSpec(
                name="Outro",
                duration_ms=8_000,
                positive_styles=["gentle strings", "soft fade out"],
            ),
        ],
        instrumental=True,
    )


def test_build_composition_plan_formats_headers_and_instrumental_tags() -> None:
    plan = _sample_plan()
    assert len(plan.chunks) == 2

    intro = plan.chunks[0]
    assert intro.text == "[Intro]"
    assert intro.duration_ms == 10_000
    assert "vocals" in (intro.negative_styles or [])
    assert "lyrics" in (intro.negative_styles or [])
    assert "singing" in (intro.negative_styles or [])
    assert "heavy metal" in (intro.negative_styles or [])


def test_build_composition_plan_validates_chunk_duration() -> None:
    with pytest.raises(ValueError, match="duration_ms=2000"):
        build_composition_plan(
            [
                SectionSpec(
                    name="Too Short",
                    duration_ms=2_000,
                    positive_styles=["ambient"],
                )
            ]
        )


def test_build_composition_plan_validates_max_total_duration() -> None:
    sections = [
        SectionSpec(name=f"Part {i}", duration_ms=120_000, positive_styles=["ambient"])
        for i in range(6)  # 720s > 600s max
    ]
    with pytest.raises(ValueError, match="Total composition duration"):
        build_composition_plan(sections)


def test_save_and_load_plan_roundtrip(tmp_path: Path) -> None:
    plan = _sample_plan()
    plan_file = save_composition_plan(plan, tmp_path / "nested" / "plan.json")
    loaded = load_composition_plan(plan_file)
    assert loaded.model_dump() == plan.model_dump()


@pytest.mark.parametrize(
    "filename",
    [
        "examples/cinematic_video_plan.json",
        "examples/youtube_background_plan.json",
    ],
)
def test_example_plans_are_valid(filename: str) -> None:
    plan = load_composition_plan(REPO_ROOT / filename)
    assert len(plan.chunks) >= 2


def test_create_plan_calls_sdk_with_music_v2_5() -> None:
    mock_sdk = MagicMock()
    expected = _sample_plan()
    mock_sdk.music.composition_plan.create.return_value = expected

    composer = VideoMusicComposer(client=mock_sdk)
    result = composer.create_plan("Upbeat tech demo background", duration_ms=30_000)

    assert result == expected
    mock_sdk.music.composition_plan.create.assert_called_once_with(
        prompt="Upbeat tech demo background",
        model_id=DEFAULT_MODEL_ID,
        music_length_ms=30_000,
    )


def test_compose_from_plan_writes_audio_file(tmp_path: Path) -> None:
    mock_sdk = MagicMock()
    mock_sdk.music.compose.return_value = iter([b"ID3", b"\x00\x01\x02audio"])

    composer = VideoMusicComposer(client=mock_sdk)
    plan = _sample_plan()
    out_file = tmp_path / "out" / "track.mp3"

    written = composer.compose_from_plan(
        plan,
        out_file,
        output_format="mp3_48000_192",
        seed=42,
        sign_with_c2pa=True,
    )

    assert written == out_file
    assert out_file.read_bytes() == b"ID3\x00\x01\x02audio"
    mock_sdk.music.compose.assert_called_once_with(
        composition_plan=plan,
        model_id=DEFAULT_MODEL_ID,
        output_format="mp3_48000_192",
        seed=42,
        sign_with_c_2_pa=True,
    )


def test_compose_from_prompt_defaults_to_instrumental(tmp_path: Path) -> None:
    mock_sdk = MagicMock()
    mock_sdk.music.compose.return_value = iter([b"audio-bytes"])

    composer = VideoMusicComposer(client=mock_sdk)
    out_file = tmp_path / "bg.mp3"
    composer.compose_from_prompt("Calm lo-fi beat", out_file, duration_ms=15_000)

    assert out_file.read_bytes() == b"audio-bytes"
    mock_sdk.music.compose.assert_called_once_with(
        prompt="Calm lo-fi beat",
        force_instrumental=True,
        model_id=DEFAULT_MODEL_ID,
        output_format="auto",
        sign_with_c_2_pa=False,
        music_length_ms=15_000,
    )


def test_bad_prompt_error_exposes_suggestion(tmp_path: Path) -> None:
    mock_sdk = MagicMock()
    mock_sdk.music.compose.side_effect = ApiError(
        status_code=400,
        body={
            "detail": {
                "status": "bad_prompt",
                "data": {"prompt_suggestion": "An epic orchestral rock instrumental"},
            }
        },
    )

    composer = VideoMusicComposer(client=mock_sdk)
    with pytest.raises(MusicCompositionError) as exc_info:
        composer.compose_from_prompt("Sounds like Bohemian Rhapsody", tmp_path / "out.mp3")

    assert exc_info.value.error_status == "bad_prompt"
    assert exc_info.value.prompt_suggestion == "An epic orchestral rock instrumental"


def test_bad_composition_plan_error_exposes_suggestion(tmp_path: Path) -> None:
    suggested = {
        "chunks": [
            {
                "text": "[Intro]",
                "duration_ms": 5000,
                "positive_styles": ["original synthwave"],
            }
        ]
    }
    mock_sdk = MagicMock()
    mock_sdk.music.compose.side_effect = ApiError(
        status_code=400,
        body={
            "detail": {
                "status": "bad_composition_plan",
                "data": {"composition_plan_suggestion": suggested},
            }
        },
    )

    composer = VideoMusicComposer(client=mock_sdk)
    with pytest.raises(MusicCompositionError) as exc_info:
        composer.compose_from_plan(_sample_plan(), tmp_path / "out.mp3")

    assert exc_info.value.error_status == "bad_composition_plan"
    assert exc_info.value.composition_plan_suggestion == suggested


def test_cli_validate_example_plan(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = compose_music.main(
        ["validate", str(REPO_ROOT / "examples/cinematic_video_plan.json")]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "50.0s total" in captured.out
    assert "Validation passed." in captured.out


def test_cli_compose_from_plan(tmp_path: Path) -> None:
    mock_composer = MagicMock()
    output_file = tmp_path / "demo.mp3"

    def _fake_compose(plan_path: Path, out: Path, **kwargs: object) -> Path:
        out.write_bytes(b"fake-mp3-data")
        return out

    mock_composer.compose_from_plan.side_effect = _fake_compose

    with patch.object(compose_music, "VideoMusicComposer", return_value=mock_composer):
        exit_code = compose_music.main(
            [
                "compose",
                "--plan",
                str(REPO_ROOT / "examples/youtube_background_plan.json"),
                "--output",
                str(output_file),
            ]
        )

    assert exit_code == 0
    assert output_file.read_bytes() == b"fake-mp3-data"
