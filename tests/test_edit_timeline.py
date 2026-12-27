from __future__ import annotations

import json

from modules.edit_timeline import EditDecisionList


def test_jump_cut_timeline_maps_source_and_output_times():
    edl = EditDecisionList.from_kept_ranges(10.0, 20.0, [(0.0, 4.0), (6.0, 10.0)], source_duration=60.0)
    assert edl.output_duration == 8.0
    assert edl.map_source_time(13.0) == 3.0
    assert edl.map_source_time(15.0) is None
    assert edl.map_source_time(18.0) == 6.0
    assert edl.map_output_time(4.0) == 16.0  # cut boundary maps to incoming shot
    assert edl.map_output_time(6.0) == 18.0
    assert edl.edits[0].metadata["reason"] == "internal_cut"


def test_transcript_cues_are_shifted_and_cut_material_is_removed():
    edl = EditDecisionList.from_kept_ranges(10.0, 20.0, [(0.0, 4.0), (6.0, 10.0)])
    transcript = [
        {"start": 11.0, "duration": 0.5, "text": "before"},
        {"start": 14.5, "duration": 1.0, "text": "removed"},
        {"start": 17.0, "duration": 1.0, "text": "after"},
    ]
    mapped = edl.map_transcript(transcript)
    assert [item["text"] for item in mapped] == ["before", "after"]
    assert mapped[0]["start"] == 1.0
    assert mapped[1]["start"] == 5.0
    assert transcript[0]["start"] == 11.0  # input stays immutable


def test_timeline_round_trips_as_stable_json(tmp_path):
    edl = EditDecisionList.from_kept_ranges(2.0, 12.0, [(0.0, 3.0), (4.0, 10.0)])
    path = tmp_path / "clip.edl.json"
    edl.save(path)
    restored = EditDecisionList.load(path)
    assert restored.to_dict() == edl.to_dict()
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1


def test_invalid_overlapping_keep_ranges_are_rejected():
    try:
        EditDecisionList.from_kept_ranges(0.0, 10.0, [(0.0, 6.0), (5.0, 10.0)])
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("overlapping ranges must be rejected")
