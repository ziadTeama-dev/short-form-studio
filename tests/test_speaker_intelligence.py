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


def test_speaker_switch_inside_one_group_also_requires_hysteresis():
    listener = _face(1, 0.10)
    speaker = _face(2, 0.28)
    selector = HysteresisSelector(switch_margin=0.12, switch_frames=2)

    initial = selector.select([listener, speaker])
    assert initial.primary.track_id == 1
    assert len(initial.group) == 2

    speaking = _face(2, 0.28, speaker_score=0.95)
    pending = selector.select([listener, speaking])
    assert pending.primary.track_id == 1

    confirmed = selector.select([listener, speaking])
    assert confirmed.primary.track_id == 2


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



def test_speaker_face_evidence_timestamps_are_relative_to_the_shot():
    absolute_frames = [
        (42.5, [{"speaker_score": 0.9}]),
        (43.0, [{"speaker_score": 0.8}]),
    ]
    shot_start = 40.0
    relative_frames = [
        (timestamp - shot_start, detections)
        for timestamp, detections in absolute_frames
    ]
    assert [timestamp for timestamp, _ in relative_frames] == [2.5, 3.0]


def test_visual_sampling_assigns_per_frame_speaker_scores_to_the_matching_face(tmp_path, monkeypatch):
    from PIL import Image
    import numpy as np
    import modules.video_processor as video_processor

    def synthetic_motion(frame, box, previous_roi, size=(48, 48)):
        if size == (48, 24):
            timestamp = int(frame[0, 0, 0])
            left_face = box[0] < 100
            if timestamp < 2:
                return 0.22 if left_face else 0.01
            return 0.01 if left_face else 0.21
        return 0.0

    monkeypatch.setattr(video_processor, "_normalized_roi_motion", synthetic_motion)
    detections = [
        {
            "category": "face", "bbox": (0.10, 0.10, 0.15, 0.40),
            "confidence": 0.95, "importance": 0.58, "source": "test",
        },
        {
            "category": "face", "bbox": (0.70, 0.10, 0.15, 0.40),
            "confidence": 0.95, "importance": 0.58, "source": "test",
        },
    ]
    records = []
    for timestamp in range(4):
        frame_path = tmp_path / f"frame_{timestamp}.png"
        Image.fromarray(np.full((100, 200, 3), timestamp, dtype=np.uint8)).save(frame_path)
        records.append((float(timestamp), [dict(item) for item in detections], frame_path))

    turns = [
        {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
        {"start": 2.0, "end": 4.0, "speaker_id": "SPEAKER_01"},
    ]
    annotated, report = video_processor._apply_speaker_evidence_to_shot(
        records, turns, shot_index=3,
    )

    assert report["assignments"] == 2
    assert report["unmapped_speakers"] == 0
    assert annotated[0][1][0]["speaker_score"] > annotated[0][1][1]["speaker_score"]
    assert annotated[2][1][1]["speaker_score"] > annotated[2][1][0]["speaker_score"]
    assert annotated[0][1][0]["speaker_score"] > 0.8
    assert annotated[2][1][1]["speaker_score"] > 0.8
