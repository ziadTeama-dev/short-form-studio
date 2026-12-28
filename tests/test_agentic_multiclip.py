"""Regression tests for Agentic candidate integration and multi-clip selection."""
from modules.candidate_engine import Candidate
from modules.gemini_analyzer import (
    AgenticVideoReview,
    CandidateRanking,
    ScoredCandidate,
    ViralSegment,
    _agentic_candidates,
    _agentic_video_review,
    _build_analysis_cache_key,
    _candidate_overlaps_segments,
    _select_backup_candidates,
    _run_candidate_ranking,
    _select_diverse_segments,
    _verified_agentic_observations,
)


def _candidate(candidate_id, start, end, source_type="transcript"):
    return Candidate(
        candidate_id=candidate_id,
        start_time=float(start),
        end_time=float(end),
        text=f"candidate {candidate_id}",
        hook_hint=0.7,
        density_hint=0.7,
        source_type=source_type,
    )


def _segment(candidate_id, start, end, score=80):
    return ViralSegment(
        source_candidate_id=candidate_id,
        start_time=float(start),
        end_time=float(end),
        virality_score=score,
        hook_score=80,
        retention_score=80,
        emotional_score=75,
        value_score=80,
        visual_score=50,
        context_score=82,
        story_completeness_score=90,
        story_complete=True,
        shareability_score=80,
        title=f"Complete moment {candidate_id}",
        hook="A truthful opening hook",
        caption="A clear caption",
        cta="Follow for more",
        reason="Complete and independently understandable moment",
    )


def test_requested_count_and_agentic_mode_are_part_of_analysis_cache_key():
    shared = dict(
        video_id="source-123",
        model_name="gemini-3.8-flash",
        platform_key="tiktok",
        video_title="Test source",
        video_duration=240.0,
        transcript_data=[],
        frame_count=0,
        shot_boundaries=[0.0, 240.0],
        creator_brief={},
    )
    one_clip = _build_analysis_cache_key(**shared, max_clips=1, agentic_video_enabled=False)
    five_clips = _build_analysis_cache_key(**shared, max_clips=5, agentic_video_enabled=False)
    agentic = _build_analysis_cache_key(**shared, max_clips=5, agentic_video_enabled=True)
    assert one_clip != five_clips
    assert five_clips != agentic


def test_agentic_missed_moments_become_only_valid_non_duplicate_candidates():
    existing = [_candidate(4, 10.0, 30.0)]
    review = AgenticVideoReview(
        candidate_observations=[],
        additional_moments=[
            {
                "start_time": 12.0,
                "end_time": 29.0,
                "description": "Overlaps the existing discovery",
                "visual_evidence": "Same visible scene",
                "audio_evidence": "Same speech passage",
                "confidence": 90,
            },
            {
                "start_time": 60.0,
                "end_time": 82.0,
                "description": "A separate visual and audio moment",
                "visual_evidence": "A clear scene change and visible action",
                "audio_evidence": "A distinct spoken reaction",
                "confidence": 84,
            },
            {
                "start_time": 95.0,
                "end_time": 101.0,
                "description": "Too short for the configured clip minimum",
                "visual_evidence": "A brief shot",
                "audio_evidence": "A short sound",
                "confidence": 70,
            },
        ],
    )

    result = _agentic_candidates(review, existing, [], video_duration=120.0)

    assert len(result) == 1
    assert result[0].candidate_id == 5
    assert result[0].source_type == "agentic_video"
    assert result[0].start_time == 60.0
    assert result[0].end_time == 82.0
    assert len(result[0].event_evidence) == 2


def test_backup_candidate_overlap_guard_only_rejects_existing_story_regions():
    candidates = [_candidate(1, 5, 25), _candidate(2, 55, 75)]
    selected = [_segment(1, 5, 25)]
    assert _candidate_overlaps_segments(candidates[0], selected)
    assert not _candidate_overlaps_segments(candidates[1], selected)


def test_backup_recovery_does_not_let_rejected_candidate_block_overlapping_alternative():
    candidates = [
        _candidate(1, 10, 35),
        _candidate(2, 15, 40),
        _candidate(3, 60, 85),
        _candidate(4, 62, 83),
    ]
    # Candidate 1 was already tried and rejected by story validation. Candidate
    # 2 overlaps that rejected window but should remain eligible. Candidate 4
    # overlaps candidate 3, which did survive validation, so it must be blocked.
    retained = [_segment(3, 60, 85)]
    backups = _select_backup_candidates(
        candidates,
        attempted_candidate_ids={1, 3},
        retained_segments=retained,
    )

    assert [candidate.candidate_id for candidate in backups] == [2]


def test_multi_clip_diversity_selection_preserves_distinct_candidates():
    segments = [
        _segment(1, 5, 25, 94),
        _segment(2, 60, 80, 90),
        _segment(3, 120, 140, 88),
        _segment(4, 180, 200, 86),
    ]
    selected = _select_diverse_segments(segments, 240.0, max_count=3)
    assert len(selected) == 3
    assert len({item.source_candidate_id for item in selected}) == 3



def test_agentic_observations_must_match_candidate_id_and_timestamp_window():
    from modules.gemini_analyzer import AgenticCandidateEvidence

    candidates = [_candidate(10, 20.0, 40.0)]
    observations = [
        AgenticCandidateEvidence(
            candidate_id=10, start_time=22.0, end_time=25.0,
            visual_evidence="A visible reaction occurs in this interval",
            audio_evidence="A distinct spoken response is audible",
            context_evidence="The response follows the preceding question",
            confidence=88,
        ),
        AgenticCandidateEvidence(
            candidate_id=10, start_time=45.0, end_time=48.0,
            visual_evidence="A different scene is visible",
            audio_evidence="A different voice is audible",
            context_evidence="This is outside the candidate interval",
            confidence=91,
        ),
        AgenticCandidateEvidence(
            candidate_id=999, start_time=22.0, end_time=25.0,
            visual_evidence="An unlinked event",
            audio_evidence="Unlinked audio",
            context_evidence="No verified candidate mapping",
            confidence=70,
        ),
    ]

    verified = _verified_agentic_observations(observations, candidates)

    assert len(verified) == 1
    assert verified[0].candidate_id == 10
    assert verified[0].start_time == 22.0



def test_agentic_video_skips_sources_below_minimum_duration(tmp_path):
    source = tmp_path / "short-source.mp4"
    source.write_bytes(b"test video placeholder")
    progress = []

    result = _agentic_video_review(
        api_key="not-used",
        model_name="gemini-3.8-flash",
        video_path=source,
        candidates=[],
        video_duration=60.0,
        progress_callback=lambda message, fraction: progress.append((message, fraction)),
    )

    assert result is None
    assert progress
    assert "shorter than" in progress[-1][0]


def _ranking_fixture():
    return CandidateRanking(candidates=[
        ScoredCandidate(
            candidate_id=index,
            hook_score=80,
            retention_score=82,
            emotional_score=75,
            value_score=80,
            visual_score=50,
            context_score=84,
            story_completeness_score=90,
            story_complete=True,
            shareability_score=78,
            reason="Grounded candidate ranking fixture",
        )
        for index in (1, 2, 3)
    ])


def test_candidate_ranking_uses_background_mode_and_persists_successful_result(tmp_path):
    from unittest.mock import patch

    cache_path = tmp_path / "ranking.json"
    expected = _ranking_fixture()

    with (
        patch("modules.gemini_analyzer.GEMINI_BACKGROUND_RANKING", True),
        patch("modules.gemini_analyzer._background_json", return_value=expected) as background,
        patch("modules.gemini_analyzer._call_json") as synchronous,
    ):
        first = _run_candidate_ranking(
            object(), "gemini-test", [{"type": "text", "text": "rank"}],
            cache_path=cache_path,
        )
        background.assert_called_once()
        synchronous.assert_not_called()

    assert first == expected
    assert cache_path.is_file()

    with (
        patch("modules.gemini_analyzer.GEMINI_BACKGROUND_RANKING", True),
        patch("modules.gemini_analyzer._background_json", side_effect=AssertionError("must use cache")),
    ):
        resumed = _run_candidate_ranking(
            object(), "gemini-test", [{"type": "text", "text": "rank"}],
            cache_path=cache_path,
        )
    assert resumed == expected


def test_candidate_ranking_falls_back_to_long_timeout_sync_when_background_is_unsupported(tmp_path):
    from unittest.mock import patch

    expected = _ranking_fixture()
    cache_path = tmp_path / "ranking.json"
    with (
        patch("modules.gemini_analyzer.GEMINI_BACKGROUND_RANKING", True),
        patch("modules.gemini_analyzer._background_json", side_effect=RuntimeError("background is not supported")),
        patch("modules.gemini_analyzer._call_json", return_value=expected) as synchronous,
    ):
        result = _run_candidate_ranking(
            object(), "gemini-test", [{"type": "text", "text": "rank"}],
            cache_path=cache_path,
        )
    assert result == expected
    synchronous.assert_called_once()
    assert cache_path.is_file()
