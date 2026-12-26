from types import SimpleNamespace

from modules.candidate_review import filter_sort_review_candidates


def _candidate(start, end, score, *, story=True, kind="interview", evidence="A setup"):
    return SimpleNamespace(
        start_time=start,
        end_time=end,
        virality_score=score,
        story_complete=story,
        content_type=kind,
        opening_evidence=evidence,
        setup_evidence="Not provided",
        payoff_evidence="Not provided",
    )


def test_sorting_preserves_original_widget_identity():
    rows = filter_sort_review_candidates(
        [_candidate(20, 30, 80), _candidate(5, 25, 92), _candidate(2, 80, 40)],
        sort_by="Highest editorial potential",
    )
    assert [idx for idx, _ in rows] == [2, 1, 3]


def test_story_duration_and_content_filters_compose():
    segments = [
        _candidate(0, 12, 80, story=True, kind="interview"),
        _candidate(12, 33, 90, story=False, kind="gaming"),
        _candidate(40, 76, 70, story=True, kind="interview"),
    ]
    rows = filter_sort_review_candidates(
        segments,
        story_filter="Likely complete story",
        duration_filter="30–60s",
        content_type_filter="interview",
    )
    assert [idx for idx, _ in rows] == [3]


def test_missing_editorial_evidence_is_not_filled_in_or_guessed():
    segments = [
        _candidate(0, 10, 80, evidence=""),
        _candidate(10, 20, 90, evidence="Not provided"),
        _candidate(20, 30, 70, evidence="The question establishes context."),
    ]
    missing = filter_sort_review_candidates(segments, story_filter="Missing editorial evidence")
    present = filter_sort_review_candidates(segments, story_filter="Has editorial evidence")
    assert [idx for idx, _ in missing] == [1, 2]
    assert [idx for idx, _ in present] == [3]


def test_filter_result_keeps_stable_original_indices_for_widget_keys():
    segments = [_candidate(0, 8, 1), _candidate(10, 30, 2), _candidate(40, 100, 3)]
    rows = filter_sort_review_candidates(segments, duration_filter="15–30s")
    assert [idx for idx, _ in rows] == [2]
