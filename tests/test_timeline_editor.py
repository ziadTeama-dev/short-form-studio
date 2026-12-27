from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from modules.edit_timeline import EditDecisionList
from modules.timeline_editor import (
    build_edit_timeline, compose_edit_timelines, create_timeline_montage,
    delete_piece, move_piece, split_piece, trim_piece, validate_ranges,
)


def test_split_trim_remove_and_reorder_timeline_pieces():
    ranges = [{"start": 10.0, "end": 20.0}]
    split = split_piece(ranges, 0, 15.0)
    assert split == [{"start": 10.0, "end": 15.0}, {"start": 15.0, "end": 20.0}]
    trimmed = trim_piece(split, 0, 10.5, 15.0, 10.0, 20.0)
    assert trimmed[0] == {"start": 10.5, "end": 15.0}
    moved = move_piece(trimmed, 0, 1)
    assert moved == [{"start": 15.0, "end": 20.0}, {"start": 10.5, "end": 15.0}]
    deleted = delete_piece(moved, 1, 10.0, 20.0)
    assert deleted == [{"start": 15.0, "end": 20.0}]


def test_validate_ranges_rejects_overlapping_or_too_short_output():
    with pytest.raises(ValueError, match="cannot overlap"):
        validate_ranges([(10, 16), (15, 20)], 10, 20, min_total_seconds=0.01)
    with pytest.raises(ValueError, match="at least 8"):
        validate_ranges([(10, 17)], 10, 20)


def test_edl_handles_non_chronological_output_order():
    edl = build_edit_timeline(
        [(25, 30), (10, 15)], clip_start=10, clip_end=30, source_duration=90,
    )
    assert edl.output_duration == pytest.approx(10)
    assert edl.map_output_time(2) == pytest.approx(27)
    assert edl.map_output_time(7) == pytest.approx(12)
    assert edl.map_source_time(12) == pytest.approx(7)
    assert edl.map_source_time(27) == pytest.approx(2)
    assert edl.map_source_time(18) is None
    mapped = edl.map_transcript([
        {"start": 11, "duration": 1, "text": "second in output"},
        {"start": 26, "duration": 1, "text": "first in output"},
    ])
    assert [cue["text"] for cue in mapped] == ["first in output", "second in output"]
    assert mapped[0]["start"] == pytest.approx(1)
    assert mapped[1]["start"] == pytest.approx(6)


def test_composes_manual_timeline_with_post_render_jump_cuts():
    source_to_montage = build_edit_timeline(
        [(10, 14), (20, 26)], clip_start=10, clip_end=26, source_duration=60,
    )
    montage_to_output = EditDecisionList.from_kept_ranges(
        0, 10, [(0, 3), (5, 10)], source_duration=10,
    )
    composed = compose_edit_timelines(source_to_montage, montage_to_output)
    assert composed.output_duration == pytest.approx(8)
    assert composed.map_source_time(12) == pytest.approx(2)
    assert composed.map_source_time(22) == pytest.approx(4)
    assert composed.map_source_time(13.5) is None
    assert composed.map_output_time(4) == pytest.approx(22)
    # Removal records must remain source-relative, not montage-relative.
    assert all(edit.source_start is None or edit.source_start >= 10 for edit in composed.edits)


def test_ffmpeg_builds_a_real_montage_and_keeps_audio(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg and ffprobe are required for this media integration test")
    source = tmp_path / "source.mp4"
    command = [
        ffmpeg, "-y", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24:duration=16",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=16",
        "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", str(source),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
    output = tmp_path / "montage.mp4"
    montage_path, edl = create_timeline_montage(
        ffmpeg, source, output, [(0, 4), (8, 12)], source_duration=16,
        clip_start=0, clip_end=16, has_audio=True,
    )
    assert Path(montage_path).is_file()
    assert edl.output_duration == pytest.approx(8)
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type",
         "-of", "json", montage_path], capture_output=True, text=True, check=True, timeout=30,
    )
    data = json.loads(probe.stdout)
    assert float(data["format"]["duration"]) == pytest.approx(8, abs=0.25)
    assert {stream["codec_type"] for stream in data["streams"]} >= {"video", "audio"}


def test_pipeline_render_routes_timeline_ranges_through_montage_and_source_edl(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for this integration test")
    from unittest.mock import patch
    from types import SimpleNamespace
    import modules.pipeline as pipeline
    from modules.edit_timeline import EditDecisionList
    from modules.platforms import get_platform_profile
    from modules.video_processor import ProcessClipResult

    source = tmp_path / "source_for_pipeline.mp4"
    subprocess.run([
        ffmpeg, "-y", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24:duration=16",
        "-f", "lavfi", "-i", "sine=frequency=550:sample_rate=48000:duration=16",
        "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", str(source),
    ], check=True, capture_output=True, text=True, timeout=90)
    output_dir = tmp_path / "exports"
    output_dir.mkdir()
    segment = SimpleNamespace(
        start_time=0.0, end_time=16.0, title="Edited timeline", virality_score=90,
        content_type="other", reframing_strategy="auto", caption_preset="normal", caption_layout="normal",
        edit_ranges=[{"start": 0.0, "end": 4.0}, {"start": 8.0, "end": 12.0}],
    )
    transcript = [
        {"start": 1.0, "duration": 0.5, "text": "opening"},
        {"start": 9.0, "duration": 0.5, "text": "later"},
    ]
    montage_seen = {}

    def fake_process_clip(input_path, output_path, start, end, **kwargs):
        montage_seen["path"] = Path(input_path)
        montage_seen["exists_during_render"] = Path(input_path).is_file()
        montage_seen["transcript"] = kwargs["transcript"]
        montage_seen["start"] = start
        montage_seen["end"] = end
        return ProcessClipResult(
            path=str(output_path), start_time=0.0, end_time=8.0, duration=8.0,
            jump_cuts_applied=False, seconds_removed_by_pacing=0.0,
            edit_timeline=EditDecisionList.from_kept_ranges(0, 8, [(0, 8)], source_duration=8),
        )

    with patch.object(pipeline, "OUTPUT_DIR", output_dir), \
         patch.object(pipeline, "process_clip", side_effect=fake_process_clip), \
         patch.object(pipeline, "validate_rendered_clip", return_value={"duration": 8.0, "width": 1080, "height": 1920, "codec": "h264"}), \
         patch.object(pipeline, "write_sidecar_captions", return_value={"srt": None, "vtt": None}) as sidecar_mock, \
         patch.object(pipeline, "make_output_filename", return_value="timeline-pipeline.mp4"):
        result = pipeline._render_one_clip(
            job_id="test-timeline", idx=1, segment=segment, actual_video_path=source,
            transcript_for_render=transcript, shot_boundaries=[0.0, 4.0, 8.0, 12.0, 16.0],
            source_id="source", options=pipeline.PipelineOptions(
                export_subtitles=True, export_thumbnail=False, write_analytics=False, tighten_pacing=False,
            ), platform_profile=get_platform_profile("tiktok"), source_has_audio=True, source_duration=16,
        )
    assert montage_seen["exists_during_render"] is True
    assert montage_seen["path"] != source
    assert (montage_seen["start"], montage_seen["end"]) == pytest.approx((0, 8))
    assert [cue["start"] for cue in montage_seen["transcript"]] == pytest.approx([1, 5])
    assert result.edit_timeline_path is not None
    final_edl = EditDecisionList.load(result.edit_timeline_path)
    assert final_edl.map_source_time(9) == pytest.approx(5)
    assert final_edl.map_output_time(5) == pytest.approx(9)
    mapped_sidecar = sidecar_mock.call_args.args[0]
    assert [cue["text"] for cue in mapped_sidecar] == ["opening", "later"]
    assert [cue["start"] for cue in mapped_sidecar] == pytest.approx([1, 5])
    assert not montage_seen["path"].exists(), "temporary montage must be removed after rendering"
