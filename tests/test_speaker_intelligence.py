import pytest

from modules.speaker_intelligence import (
    SpeakerIntelligenceError,
    active_speakers_at,
    diarize_video,
    map_speakers_to_faces,
    map_turns_through_timeline,
    normalize_speaker_turns,
)

from modules.framing.relationships import HysteresisSelector
from modules.framing.targets import TrackedTarget


def _face(track_id, x, speaker_score=0.0):
    return TrackedTarget(
        track_id=track_id,
        category="face",
        bbox=(x, 0.2, 0.14, 0.28),
        confidence=0.95,
        importance=0.58,
        state="confirmed",
        hits=5,
        age=5,
        speaker_score=speaker_score,
    )


def test_diarization_linked_speaker_wins_after_hysteresis_not_in_one_sample():
    listener = _face(1, 0.08)
    speaker = _face(2, 0.78, speaker_score=0.95)
    selector = HysteresisSelector(switch_margin=0.12, switch_frames=2)

    first = selector.select([listener])
    assert first.primary.track_id == 1

    pending = selector.select([listener, speaker])
    assert pending.primary.track_id == 1
    assert not pending.switched

    confirmed = selector.select([listener, speaker])
    assert confirmed.primary.track_id == 2
    assert confirmed.switched


def test_normalize_speaker_turns_drops_invalid_rows_and_clamps_duration():
    turns = normalize_speaker_turns(
        [
            {"start": -1, "end": 2, "speaker_id": "SPEAKER_00"},
            {"start": 3, "end": 8, "speaker_id": "SPEAKER_01"},
            {"start": 5, "end": 4, "speaker_id": "SPEAKER_02"},
            {"start": 1, "end": 2, "speaker_id": ""},
        ],
        duration=6,
    )
    assert turns == [
        {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
        {"start": 3.0, "end": 6.0, "speaker_id": "SPEAKER_01"},
    ]


def test_active_speakers_uses_half_open_intervals_and_preserves_overlap():
    turns = [
        {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
        {"start": 1.0, "end": 3.0, "speaker_id": "SPEAKER_01"},
    ]
    assert active_speakers_at(turns, 0.5) == ["SPEAKER_00"]
    assert active_speakers_at(turns, 1.5) == ["SPEAKER_00", "SPEAKER_01"]
    assert active_speakers_at(turns, 2.0) == ["SPEAKER_01"]
    assert active_speakers_at(turns, 3.0) == []


def test_audio_visual_mapping_identifies_two_distinct_face_tracks():
    turns = [
        {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
        {"start": 2.0, "end": 4.0, "speaker_id": "SPEAKER_01"},
    ]
    observations = []
    for timestamp in (0.25, 0.75, 1.25, 1.75):
        observations.extend([
            {"timestamp": timestamp, "shot_id": 0, "track_id": 10, "mouth_motion": 0.22},
            {"timestamp": timestamp, "shot_id": 0, "track_id": 20, "mouth_motion": 0.01},
        ])
    for timestamp in (2.25, 2.75, 3.25, 3.75):
        observations.extend([
            {"timestamp": timestamp, "shot_id": 0, "track_id": 10, "mouth_motion": 0.01},
            {"timestamp": timestamp, "shot_id": 0, "track_id": 20, "mouth_motion": 0.21},
        ])

    mapping = map_speakers_to_faces(observations, turns)

    assert mapping[(0, "SPEAKER_00")]["track_id"] == 10
    assert mapping[(0, "SPEAKER_01")]["track_id"] == 20
    assert mapping[(0, "SPEAKER_00")]["samples"] == 4


def test_audio_visual_mapping_rejects_ambiguous_faces():
    turns = [{"start": 0.0, "end": 3.0, "speaker_id": "SPEAKER_00"}]
    observations = []
    for timestamp in (0.25, 0.75, 1.25, 1.75):
        observations.extend([
            {"timestamp": timestamp, "track_id": 10, "mouth_motion": 0.15},
            {"timestamp": timestamp, "track_id": 20, "mouth_motion": 0.149},
        ])
    assert map_speakers_to_faces(observations, turns) == {}


def test_audio_visual_mapping_leaves_off_screen_speaker_unassigned():
    turns = [{"start": 0.0, "end": 3.0, "speaker_id": "SPEAKER_00"}]
    observations = [
        {"timestamp": timestamp, "track_id": 10, "mouth_motion": 0.0}
        for timestamp in (0.25, 0.75, 1.25, 1.75)
    ]
    assert map_speakers_to_faces(observations, turns) == {}


def test_mapping_turns_through_non_chronological_timeline_segments():
    turns = [{"start": 3.0, "end": 5.0, "speaker_id": "SPEAKER_00"}]
    segments = [
        {"source_start": 0.0, "source_end": 4.0, "output_start": 0.0, "speed": 1.0},
        {"source_start": 8.0, "source_end": 10.0, "output_start": 4.0, "speed": 1.0},
    ]
    mapped = map_turns_through_timeline(turns, segments)
    assert mapped == [
        {"start": 3.0, "end": 4.0, "speaker_id": "SPEAKER_00"},
    ]


def test_diarization_requires_token_without_leaking_or_loading_a_model(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"not decoded because token validation happens first")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)

    with pytest.raises(SpeakerIntelligenceError, match="HF_TOKEN is not set"):
        diarize_video(source, tmp_path / "cache")
