import pytest

from modules.timeline_editor import build_edit_timeline

from modules.transcript_edits import (
    apply_cue_text_corrections,
    cues_for_interval,
    cues_overlapping_ranges,
    group_transcript_cues,
    subtract_intervals_from_ranges,
)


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


def test_phrase_grouping_uses_timestamps_and_punctuation_without_inventing_text():
    cues = [
        {"start": 1.0, "duration": 0.2, "text": "Wait"},
        {"start": 1.25, "duration": 0.3, "text": "for"},
        {"start": 1.6, "duration": 0.2, "text": "it!"},
        {"start": 2.0, "duration": 0.2, "text": "Again"},
        {"start": 2.6, "duration": 0.3, "text": "now"},
    ]
    groups = group_transcript_cues(cues)
    assert [group["text"] for group in groups] == ["Wait for it!", "Again now"]
    assert groups[0]["start"] == pytest.approx(1.0)
    assert groups[0]["end"] == pytest.approx(1.8)
    assert [cue["text"] for cue in groups[1]["cues"]] == ["Again", "now"]


def test_cues_overlapping_timeline_only_includes_retained_source_cues():
    cues = [
        {"start": 1.0, "duration": 0.4, "text": "kept-before"},
        {"start": 4.0, "duration": 0.4, "text": "removed"},
        {"start": 7.0, "duration": 0.4, "text": "kept-after"},
    ]
    result = cues_overlapping_ranges(cues, [(0.0, 3.0), (6.0, 9.0)])
    assert [cue["text"] for cue in result] == ["kept-before", "kept-after"]
    assert [cue["text"] for cue in cues] == ["kept-before", "removed", "kept-after"]


def test_subtracting_transcript_phrases_splits_timeline_and_keeps_source_order():
    ranges = [{"start": 0.0, "end": 12.0}]
    result = subtract_intervals_from_ranges(ranges, [(4.0, 6.0)], padding_seconds=0.1)
    assert result == [{"start": 0.0, "end": 3.9}, {"start": 6.1, "end": 12.0}]


def test_subtracting_phrase_preserves_existing_output_order_and_drops_tiny_fragments():
    ranges = [{"start": 10.0, "end": 15.0}, {"start": 1.0, "end": 5.0}]
    result = subtract_intervals_from_ranges(
        ranges, [(10.0, 10.1), (3.0, 3.5)], padding_seconds=0.0, min_piece_seconds=0.25,
    )
    assert result == [
        {"start": 10.1, "end": 15.0},
        {"start": 1.0, "end": 3.0},
        {"start": 3.5, "end": 5.0},
    ]


def test_subtracting_invalid_or_non_overlapping_phrase_fails_safely():
    with pytest.raises(ValueError, match="does not overlap"):
        subtract_intervals_from_ranges([(0.0, 5.0)], [(8.0, 9.0)], padding_seconds=0.0)
    with pytest.raises(ValueError, match="delete the entire clip"):
        subtract_intervals_from_ranges([(0.0, 5.0)], [(0.0, 5.0)], padding_seconds=0.0)


def test_removed_transcript_phrase_is_absent_from_final_edl_caption_timeline():
    retained = subtract_intervals_from_ranges(
        [(0.0, 12.0)], [(4.0, 6.0)], padding_seconds=0.0,
    )
    edl = build_edit_timeline(retained, clip_start=0, clip_end=12, source_duration=12)
    mapped = edl.map_transcript([
        {"start": 2.0, "duration": 0.4, "text": "kept before"},
        {"start": 4.5, "duration": 0.4, "text": "phrase removed"},
        {"start": 6.5, "duration": 0.4, "text": "kept after"},
    ])
    assert [cue["text"] for cue in mapped] == ["kept before", "kept after"]
    assert mapped[1]["start"] == pytest.approx(4.5)
    assert edl.output_duration == pytest.approx(10.0)
