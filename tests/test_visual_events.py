from __future__ import annotations

import shutil
import subprocess

import pytest

from modules.candidate_engine import generate_candidates, generate_visual_event_candidates
from modules.gemini_analyzer import _build_analysis_cache_key, _candidate_text
from modules.visual_events import analyze_visual_motion_events, events_from_motion_levels


def _motion_event(start: float = 25.0, confidence: float = 0.68) -> dict:
    return {
        "event_type": "motion_spike",
        "start_time": start,
        "end_time": start + 1.0,
        "confidence": confidence,
        "provenance": "visual_signal_heuristic",
        "detector": "sparse_optical_flow_v1",
        "features": {
            "mean_flow_magnitude": 0.82,
            "p90_flow_magnitude": 3.4,
            "baseline_mean_magnitude": 0.05,
            "relative_change": 5.47,
        },
    }


def test_sparse_motion_levels_emit_only_timestamped_heuristic_events():
    levels = [(0.05, 0.2)] * 5 + [(0.82, 3.4)] + [(0.06, 0.3)] * 6
    events = events_from_motion_levels(levels, sample_fps=1.0)
    assert events
    assert events[0]["event_type"] == "motion_spike"
    assert 4.5 <= events[0]["start_time"] <= 5.5
    assert events[0]["provenance"] == "visual_signal_heuristic"
    assert events[0]["detector"] == "sparse_optical_flow_v1"
    assert "semantic_label" not in events[0]
    assert 0.0 <= events[0]["confidence"] <= 1.0


def test_motion_proxy_candidates_are_bounded_and_semantically_cautious():
    candidates = generate_visual_event_candidates([], [_motion_event()], 100.0, max_candidates=4)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.source_type == "visual_motion_proxy"
    assert "cause/action/interactions unverified" in candidate.text
    assert candidate.event_evidence
    combined = generate_candidates(
        [], max_candidates=12, video_duration=100.0,
        shot_boundaries=[], visual_events=[_motion_event()],
    )
    assert any(item.source_type == "visual_motion_proxy" for item in combined)


def test_visual_event_evidence_reaches_candidate_prompt_without_semantic_claims():
    candidates = generate_candidates(
        [{"start": 22.0, "duration": 5.0, "text": "He suddenly moved."}],
        max_candidates=12, video_duration=80.0,
        shot_boundaries=[0, 20, 40, 60, 80], visual_events=[_motion_event()],
    )
    matching = [candidate for candidate in candidates if candidate.start_time <= 25.0 < candidate.end_time]
    assert matching
    prompt = _candidate_text(matching)
    assert "motion_spike" in prompt
    assert "visual_signal_heuristic" in prompt
    assert "semantic_cause=unknown" in prompt


def test_visual_events_change_analysis_cache_identity():
    base = dict(
        video_id="source", model_name="gemini-test", platform_key="tiktok",
        video_title="Episode", video_duration=100.0, transcript_data=[],
        frame_count=4, shot_boundaries=[0.0, 20.0, 100.0], creator_brief=None,
    )
    plain = _build_analysis_cache_key(**base)
    with_event = _build_analysis_cache_key(**base, visual_events=[_motion_event()])
    assert plain != with_event


def test_ffmpeg_sparse_flow_detects_synthetic_object_position_change_and_caches(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is unavailable")
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    media = tmp_path / "motion-jump.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=12:d=12",
            "-vf",
            "drawbox=x=20:y=50:w=40:h=40:color=white:t=fill:enable='lt(t,6)',"
            "drawbox=x=160:y=50:w=40:h=40:color=white:t=fill:enable='gte(t,6)'",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(media),
        ],
        check=True, capture_output=True,
    )
    cache = tmp_path / "visual-events.json"
    events = analyze_visual_motion_events(media, cache_path=cache)
    assert any(
        event["event_type"] == "motion_spike" and 4.5 <= event["start_time"] <= 6.5
        for event in events
    ), events
    assert all(event["provenance"] == "visual_signal_heuristic" for event in events)
    assert analyze_visual_motion_events(media, cache_path=cache) == events
