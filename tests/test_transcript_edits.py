import pytest

from modules.transcript_edits import apply_cue_text_corrections, cues_for_interval


def test_interval_selection_copies_cues_and_does_not_mutate_source():
    transcript = [
        {"start": 0.0, "duration": 1.0, "text": "before"},
        {"start": 1.0, "duration": 0.5, "text": "original"},
        {"start": 1.4, "duration": 0.8, "text": "word"},
        {"start": 4.0, "duration": 1.0, "text": "after"},
    ]
    selected = cues_for_interval(transcript, 1.2, 2.0)
    assert [row["text"] for row in selected] == ["original", "word"]
    selected[0]["text"] = "corrected"
    assert transcript[1]["text"] == "original"


def test_word_correction_preserves_timing_and_changes_only_candidate_copy():
    original = [
        {"start": 1.0, "duration": 0.25, "text": "colour", "confidence": 0.9},
        {"start": 1.25, "duration": 0.3, "text": "is", "confidence": 0.8},
    ]
    corrected = apply_cue_text_corrections(original, "color\nis")
    assert [row["text"] for row in corrected] == ["color", "is"]
    assert corrected[0]["start"] == original[0]["start"]
    assert corrected[0]["duration"] == original[0]["duration"]
    assert original[0]["text"] == "colour"


def test_correction_requires_same_nonblank_line_count():
    original = [{"start": 0.0, "duration": 0.2, "text": "a"}, {"start": 0.2, "duration": 0.2, "text": "b"}]
    with pytest.raises(ValueError, match="exactly 2 lines"):
        apply_cue_text_corrections(original, "only one")
    with pytest.raises(ValueError, match="cannot be blank"):
        apply_cue_text_corrections(original, "a\n   ")
