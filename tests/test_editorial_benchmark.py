import json

import pytest

from modules.editorial_benchmark import evaluate_editorial_benchmark, read_jsonl


def test_editorial_benchmark_reports_reviewed_keep_rate_recall_and_unknown_cost():
    annotations = [
        {
            "source_id": "episode-a", "languages": ["ar-EG", "en"], "genre": "podcast",
            "highlights": [
                {"start": 0, "end": 10, "decision": "keep", "independently_understandable": True, "setup_available": True, "payoff_available": True},
                {"start": 30, "end": 40, "decision": "keep", "independently_understandable": False},
            ],
        },
        {
            "source_id": "episode-b", "language": "en", "genre": "gaming",
            "highlights": [{"start": 5, "end": 15, "decision": "keep", "setup_available": None, "payoff_available": None}],
        },
    ]
    predictions = [
        {
            "source_id": "episode-a", "candidates": [
                {"candidate_id": "a1", "rank": 1, "start": 1, "end": 10, "human_decision": "keep", "story_failure": False, "redundant": False, "caption_correction_count": 1},
                {"candidate_id": "a2", "rank": 2, "start": 18, "end": 28, "human_decision": "reject", "story_failure": True, "redundant": True, "caption_correction_count": 3},
                {"candidate_id": "a3", "rank": 3, "start": 30, "end": 40, "human_decision": "unreviewed"},
            ],
            "provider_call_count": 2,
            "known_cost_usd": None,
        },
        {
            "source_id": "episode-b", "candidates": [
                {"candidate_id": "b1", "rank": 1, "start": 70, "end": 80, "human_decision": "unreviewed"},
            ],
        },
    ]
    report = evaluate_editorial_benchmark(annotations, predictions, top_k=2, iou_threshold=0.5)
    overall = report["overall"]
    assert overall["human_keep_rate_top_k"]["value"] == 0.5
    assert overall["human_keep_rate_top_k"]["n"] == 2
    assert overall["highlight_recall_at_k"]["value"] == pytest.approx(1 / 3)
    assert overall["story_context_failure_rate"]["value"] == 0.5
    assert overall["known_cost_usd_total"]["value"] is None
    assert overall["known_cost_usd_total"]["n_observed_sources"] == 0
    assert "ar-EG" in report["by_language"]
    assert report["overall"]["mean_caption_correction_count"]["value"] == 2.0


def test_evaluator_rejects_duplicate_sources_and_invalid_intervals():
    row = {"source_id": "x", "highlights": [{"start": 4, "end": 4, "decision": "keep"}]}
    with pytest.raises(ValueError, match="Invalid highlight interval"):
        evaluate_editorial_benchmark([row], [], top_k=3)
    with pytest.raises(ValueError, match="Duplicate source_id"):
        evaluate_editorial_benchmark([{"source_id": "x", "highlights": []}, {"source_id": "x", "highlights": []}], [], top_k=3)


def test_read_jsonl_reports_line_aware_errors(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"source_id":"a"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2: invalid JSONL"):
        read_jsonl(path)
