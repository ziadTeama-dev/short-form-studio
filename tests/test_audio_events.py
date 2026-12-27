from __future__ import annotations

import shutil
import subprocess

import pytest

from modules.audio_events import analyze_audio_events, events_from_levels
from modules.candidate_engine import generate_audio_event_candidates, generate_candidates
from modules.content_types import normalized_weights
from modules.gemini_analyzer import _build_analysis_cache_key, _candidate_text


def _event(event_type: str, start: float, confidence: float = 0.72) -> dict:
    return {
        "event_type": event_type,
        "start_time": start,
        "end_time": start + 0.5,
        "confidence": confidence,
        "provenance": "signal_heuristic",
        "detector": "rms_window_heuristic_v1",
        "features": {"rms_dbfs": -16.0, "baseline_rms_dbfs": -31.0, "delta_db": 15.0},
    }


def test_energy_spikes_are_timestamped_and_never_given_semantic_labels():
    levels = [(-32.0, -20.0)] * 10 + [(-13.0, -3.0)] * 3 + [(-31.0, -20.0)] * 6
    events = events_from_levels(levels, window_seconds=0.5)
    spikes = [item for item in events if item["event_type"] == "energy_spike"]
    assert spikes
    assert all(item["provenance"] == "signal_heuristic" for item in spikes)
    assert all(item["detector"] == "rms_window_heuristic_v1" for item in spikes)
    assert all(0.0 <= item["confidence"] <= 1.0 for item in spikes)
    assert "semantic_label" not in spikes[0]
    assert "delta_db" in spikes[0]["features"]


def test_sustained_near_silence_is_separate_from_energy_spike():
    levels = [(-27.0, -17.0)] * 8 + [(-70.0, -60.0)] * 4 + [(-28.0, -18.0)] * 4
    events = events_from_levels(levels, window_seconds=0.5)
    assert any(item["event_type"] == "near_silence" for item in events)
    assert all(item["provenance"] == "signal_heuristic" for item in events)


def test_audio_events_generate_bounded_candidates_for_transcript_free_sources():
    events = [_event("energy_spike", at) for at in (10.0, 38.0, 72.0)]
    candidates = generate_audio_event_candidates([], events, 100.0, max_candidates=5)
    assert len(candidates) == 3
    assert all(item.source_type == "audio_event_proxy" for item in candidates)
    assert all("unverified" in item.text.lower() for item in candidates)
    assert all(item.event_evidence for item in candidates)

    combined = generate_candidates(
        [], max_candidates=12, min_duration=10, max_duration=90,
        video_duration=100.0, shot_boundaries=[], audio_events=events,
    )
    assert any(item.source_type == "audio_event_proxy" for item in combined)
    assert all(item.candidate_id > 0 for item in combined)


def test_audio_signal_evidence_is_fused_into_existing_candidate_prompt():
    events = [_event("energy_spike", 12.0)]
    candidates = generate_candidates(
        [{"start": 8.0, "duration": 5.0, "text": "This was unexpected."}],
        max_candidates=12, video_duration=60.0, shot_boundaries=[0, 20, 40, 60],
        audio_events=events,
    )
    overlap = [candidate for candidate in candidates if candidate.start_time <= 12.0 < candidate.end_time]
    assert overlap
    assert any(any("energy_spike" in note for note in candidate.event_evidence) for candidate in overlap)
    prompt_text = _candidate_text(overlap)
    assert "provenance=signal_heuristic" in prompt_text
    assert "semantic_cause=unknown" in prompt_text
    assert "not semantic detection" in prompt_text.lower()


def test_audio_events_affect_analysis_cache_key():
    base = dict(
        video_id="source", model_name="gemini-test", platform_key="tiktok",
        video_title="Episode", video_duration=100.0, transcript_data=[],
        frame_count=4, shot_boundaries=[0.0, 20.0, 100.0], creator_brief=None,
    )
    plain = _build_analysis_cache_key(**base)
    with_audio_events = _build_analysis_cache_key(**base, audio_events=[_event("energy_spike", 22.0)])
    assert plain != with_audio_events


def test_content_type_bias_dimensions_are_not_discarded():
    other = normalized_weights("other")
    education = normalized_weights("education")
    debate = normalized_weights("debate")
    assert "clarity" in other and "conflict" in other
    assert education["clarity"] > other["clarity"]
    assert debate["conflict"] > other["conflict"]
    assert abs(sum(education.values()) - 1.0) < 1e-9
    assert abs(sum(debate.values()) - 1.0) < 1e-9


def test_ffmpeg_streaming_detector_finds_a_known_energy_change_and_caches_it(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is unavailable")
    media = tmp_path / "signal-change.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=12:d=8",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
            "-filter:a", "volume='if(between(t,3,4),1,0.1)':eval=frame",
            "-map", "0:v:0", "-map", "1:a:0", "-t", "8",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(media),
        ],
        check=True, capture_output=True,
    )
    cache = tmp_path / "audio-events.json"
    events = analyze_audio_events(media, cache_path=cache)
    assert any(
        event["event_type"] == "energy_spike" and 2.5 <= event["start_time"] <= 4.5
        for event in events
    ), events
    assert analyze_audio_events(media, cache_path=cache) == events
