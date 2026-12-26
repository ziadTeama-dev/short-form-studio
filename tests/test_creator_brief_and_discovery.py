from types import SimpleNamespace

from modules.candidate_engine import (
    candidate_script_bucket,
    generate_candidates,
    generate_scene_candidates,
    _score_features,
    _score_hint,
)
from modules.gemini_analyzer import (
    CandidateRanking,
    ScoredCandidate,
    _build_analysis_cache_key,
    _candidate_visual_evidence_note,
    _creator_brief_text,
    _ensure_scene_proxy_coverage,
    _usable_candidate_frame_evidence,
    _validate_source_candidate_mapping,
    _ordered_ranked_candidates,
    _select_diverse_segments,
    _visual_first_shortlist,
    _frame_sampling_candidates,
    _neutralize_unobserved_ranking_visual_scores,
    _normalize_creator_brief,
    _prefilter_candidates,
    _ranking_input_parts,
    _apply_visual_evidence_constraints,
)


def test_hook_hint_is_script_neutral_for_question_and_punctuation_signals():
    english, _ = _score_hint("Why did this happen?", 4)
    arabic, _ = _score_hint("لماذا حدث هذا؟", 4)
    punctuation_poor_arabic, _ = _score_hint("الموضوع كان مختلف تماما في النهاية", 4)
    assert english > 0
    assert arabic > 0
    assert punctuation_poor_arabic >= 0
    features = _score_features("لماذا حدث هذا؟", 4)
    assert features["question_punctuation"] > 0
    assert "lexical_diversity" in features and "word_density" in features
    assert candidate_script_bucket("الموضوع كان مختلف") == "arabic_script"
    assert candidate_script_bucket("this was different") == "latin_script"
    assert candidate_script_bucket("ده was different") == "mixed_script"


def test_scene_change_path_preserves_visual_only_windows_when_transcript_is_empty():
    windows = generate_scene_candidates([], 100, [0, 20, 40, 60, 80, 100])
    assert len(windows) >= 3
    assert all(candidate.source_type == "scene_change_proxy" for candidate in windows)
    assert all("unverified" in candidate.text.lower() for candidate in windows)
    assert all(candidate_script_bucket(candidate.text, candidate.source_type) == "visual_only" for candidate in windows)

    combined = generate_candidates(
        [], max_candidates=12, min_duration=10, max_duration=90,
        video_duration=100, shot_boundaries=[0, 20, 40, 60, 80, 100],
    )
    assert len(combined) >= 3
    assert any(candidate.source_type == "scene_change_proxy" for candidate in combined)


def test_prefilter_retains_arabic_script_alongside_english_candidates():
    from modules.candidate_engine import Candidate

    candidates = []
    for index in range(1, 19):
        start = index * 30.0
        candidates.append(Candidate(index, start, start + 12, f"English sentence number {index} with details", 0.9, 0.9))
    for index in range(19, 24):
        start = index * 30.0
        candidates.append(Candidate(index, start, start + 12, f"ده شرح عربي مهم رقم {index}", 0.25, 0.6))
    selected = _prefilter_candidates(candidates, limit=9)
    assert len(selected) == 9
    assert any(candidate_script_bucket(candidate.text) == "arabic_script" for candidate in selected)


def test_creator_brief_normalization_and_cache_key_separation():
    base = _normalize_creator_brief(None)
    changed = _normalize_creator_brief({
        "content_goal": "funny moments",
        "language_preference": "Egyptian Arabic",
        "topics_avoid": ["introductions", "sponsor read"],
        "preferred_duration_min": 25,
        "preferred_duration_max": 60,
    })
    assert base["content_goal"] == "balanced/automatic"
    assert changed["topics_avoid"] == ["introductions", "sponsor read"]

    kwargs = dict(
        video_id="source123", model_name="gemini-test", platform_key="tiktok",
        video_title="Episode", video_duration=120.0,
        transcript_data=[{"start": 0.0, "duration": 1.0, "text": "one quote"}],
        frame_count=10, shot_boundaries=[0.0, 30.0, 120.0],
    )
    base_key = _build_analysis_cache_key(**kwargs, creator_brief=base)
    brief_key = _build_analysis_cache_key(**kwargs, creator_brief=changed)
    transcript_key = _build_analysis_cache_key(
        **{**kwargs, "transcript_data": [{"start": 0.0, "duration": 1.0, "text": "different quote"}]},
        creator_brief=base,
    )
    assert base_key != brief_key
    assert base_key != transcript_key


def test_cache_key_accounts_for_title_shots_and_frame_count():
    base = dict(
        video_id="source", model_name="gemini-test", platform_key="tiktok",
        video_title="Episode", video_duration=90,
        transcript_data=[], frame_count=10, shot_boundaries=[0, 90], creator_brief=None,
    )
    base_key = _build_analysis_cache_key(**base)
    assert base_key != _build_analysis_cache_key(**{**base, "video_title": "New title"})
    assert base_key != _build_analysis_cache_key(**{**base, "frame_count": 8})
    assert base_key != _build_analysis_cache_key(**{**base, "shot_boundaries": [0, 20, 90]})


def test_initial_ranking_never_attaches_unrelated_global_frames():
    parts = _ranking_input_parts("rank prompt", ["global-1.jpg", "global-2.jpg"])
    assert parts == [{"type": "text", "text": "rank prompt"}]


def test_unobserved_visual_score_is_neutral_before_shortlisting():
    values = dict(
        candidate_id=1, hook_score=80, retention_score=75, emotional_score=60,
        value_score=70, visual_score=99, context_score=90,
        story_completeness_score=95, story_complete=True, shareability_score=70,
        reason="Good setup and payoff.",
    )
    ranking = CandidateRanking(candidates=[
        ScoredCandidate(**values),
        ScoredCandidate(**{**values, "candidate_id": 2}),
        ScoredCandidate(**{**values, "candidate_id": 3}),
    ])
    _neutralize_unobserved_ranking_visual_scores(ranking)
    assert [candidate.visual_score for candidate in ranking.candidates] == [50, 50, 50]


def test_final_visual_evidence_note_names_observed_and_missing_candidate_ids():
    from modules.candidate_engine import Candidate

    candidates = [
        Candidate(1, 10, 25, "first", 0.5, 0.5),
        Candidate(2, 35, 50, "second", 0.5, 0.5),
        Candidate(3, 60, 75, "third", 0.5, 0.5),
    ]
    note = _candidate_visual_evidence_note(
        [{"candidate_id": 1, "timestamp": 17.0, "path": "one.jpg"}, {"candidate_id": 3, "timestamp": 66.0, "path": "three.jpg"}],
        candidates,
    )
    assert "candidate IDs: 1, 3" in note
    assert "NO attached visual frames: 2" in note
    assert "UNKNOWN" in note


def test_scene_proxy_candidates_survive_text_only_shortlisting_and_receive_frame_budget():
    from modules.candidate_engine import Candidate

    transcript_candidates = [
        Candidate(i, (i - 1) * 20, (i - 1) * 20 + 12, f"speech {i}", 0.9 - i * 0.01, 0.8)
        for i in range(1, 9)
    ]
    scene_candidates = [
        Candidate(100, 18, 34, "visual one", 0.0, 0.0, source_type="scene_change_proxy"),
        Candidate(101, 118, 134, "visual two", 0.0, 0.0, source_type="scene_change_proxy"),
        Candidate(102, 218, 234, "visual three", 0.0, 0.0, source_type="scene_change_proxy"),
    ]
    all_candidates = transcript_candidates + scene_candidates
    shortlist = _ensure_scene_proxy_coverage(transcript_candidates[:6], all_candidates)
    sampling = _frame_sampling_candidates(shortlist, max_candidates=6, scene_proxy_quota=2)
    assert sum(candidate.source_type == "scene_change_proxy" for candidate in shortlist) >= 2
    assert sum(candidate.source_type == "scene_change_proxy" for candidate in sampling) >= 2
    assert len(sampling) <= 6


def test_visual_score_is_neutralized_when_candidate_frames_are_missing_or_id_is_invalid():
    from types import SimpleNamespace
    from modules.candidate_engine import Candidate

    candidates = [Candidate(1, 10, 25, "speech", 0.5, 0.5)]
    segments = [
        SimpleNamespace(source_candidate_id=1, visual_score=90, uncertainty_note="Not provided"),
        SimpleNamespace(source_candidate_id=999, visual_score=95, uncertainty_note="Some uncertainty"),
    ]
    _apply_visual_evidence_constraints(segments, [], candidates)
    assert [segment.visual_score for segment in segments] == [50, 50]
    assert all("unknown" in segment.uncertainty_note.lower() for segment in segments)


def test_creator_style_and_audience_preferences_are_normalized_and_cache_relevant():
    base = _normalize_creator_brief(None)
    tailored = _normalize_creator_brief({
        "audience_level": "expert",
        "creator_style_guide": "Prefer direct sentences; use the brand term Red Falcon; CTA: ask a question.",
        "profanity_policy": "avoid",
    })
    assert base["audience_level"] == "general/unspecified"
    assert tailored["audience_level"] == "expert"
    assert tailored["profanity_policy"] == "avoid"
    assert "Red Falcon" in tailored["creator_style_guide"]
    prompt_brief = _creator_brief_text(tailored)
    assert "caption preset/layout" in prompt_brief
    assert "never censor or rewrite source transcript/captions" in prompt_brief
    kwargs = dict(
        video_id="style-source", model_name="gemini-test", platform_key="tiktok",
        video_title="episode", video_duration=120,
        transcript_data=[], frame_count=4, shot_boundaries=[0, 120],
    )
    assert _build_analysis_cache_key(**kwargs, creator_brief=base) != _build_analysis_cache_key(
        **kwargs, creator_brief=tailored,
    )


def test_visual_intent_prefilter_keeps_scene_proxy_candidates():
    from modules.candidate_engine import Candidate

    candidates = [
        Candidate(i, (i - 1) * 20.0, (i - 1) * 20.0 + 10.0, f"speech moment {i}", 0.8, 0.7)
        for i in range(1, 11)
    ] + [
        Candidate(100 + i, i * 40.0 + 3, i * 40.0 + 15, f"[VISUAL-ONLY scene {i}]", 0.0, 0.0,
                 source_type="scene_change_proxy")
        for i in range(1, 4)
    ]
    selected = _prefilter_candidates(candidates, limit=6, creator_brief={"content_goal": "reactions/gameplay"})
    assert len(selected) == 6
    assert sum(candidate.source_type == "scene_change_proxy" for candidate in selected) >= 2


def test_candidate_frame_evidence_ignores_missing_corrupt_and_foreign_frames(tmp_path):
    from PIL import Image

    good = tmp_path / "good.jpg"
    Image.new("RGB", (8, 8), (80, 90, 100)).save(good)
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_text("not an image", encoding="utf-8")
    evidence = [
        {"candidate_id": 1, "timestamp": 12.3, "path": str(good)},
        {"candidate_id": 1, "timestamp": 13.0, "path": str(tmp_path / "missing.jpg")},
        {"candidate_id": 1, "timestamp": 14.0, "path": str(corrupt)},
        {"candidate_id": 999, "timestamp": 15.0, "path": str(good)},
    ]
    evidence.append({"candidate_id": 1, "timestamp": 30.0, "path": str(good)})
    usable = _usable_candidate_frame_evidence(evidence, {1}, candidate_windows={1: (10.0, 20.0)})
    assert len(usable) == 1
    assert usable[0]["candidate_id"] == 1
    assert usable[0]["timestamp"] == 12.3
    assert _usable_candidate_frame_evidence(evidence, {1}, max_frames=0) == []


def test_final_segment_source_id_and_timestamp_must_match_a_shortlist_candidate():
    from types import SimpleNamespace
    from modules.candidate_engine import Candidate

    candidates = [Candidate(5, 40.0, 60.0, "grounded source window", 0.5, 0.5)]
    segments = [
        SimpleNamespace(source_candidate_id=5, start_time=42.0, end_time=58.0),
        SimpleNamespace(source_candidate_id=999, start_time=42.0, end_time=58.0),
        SimpleNamespace(source_candidate_id=5, start_time=70.0, end_time=85.0),
        SimpleNamespace(source_candidate_id=0, start_time=42.0, end_time=58.0),
    ]
    mapped = _validate_source_candidate_mapping(segments, candidates)
    assert mapped == [segments[0]]


def test_ranked_candidate_mapping_removes_unknown_and_duplicate_ids():
    from modules.candidate_engine import Candidate

    values = dict(
        hook_score=80, retention_score=80, emotional_score=80, value_score=80, visual_score=50,
        context_score=80, story_completeness_score=90, story_complete=True, shareability_score=80,
        reason="Grounded candidate with setup and payoff.",
    )
    ranking = CandidateRanking(candidates=[
        ScoredCandidate(candidate_id=1, **values),
        ScoredCandidate(candidate_id=1, **values),
        ScoredCandidate(candidate_id=999, **values),
        ScoredCandidate(candidate_id=2, **{**values, "story_completeness_score": 85}),
    ])
    candidates = [
        Candidate(1, 10, 35, "candidate one", 0.5, 0.5),
        Candidate(2, 80, 105, "candidate two", 0.5, 0.5),
    ]
    ordered = _ordered_ranked_candidates(ranking, candidates)
    assert [candidate.candidate_id for candidate in ordered] == [1, 2]


def test_final_pack_prefers_source_region_coverage_then_fills_strong_clusters():
    segments = [
        SimpleNamespace(start_time=10.0 + index * 5, end_time=30.0 + index * 5, virality_score=99-index)
        for index in range(8)
    ] + [
        SimpleNamespace(start_time=260.0 + index * 10, end_time=280.0 + index * 10, virality_score=85-index)
        for index in range(3)
    ]
    chosen = _select_diverse_segments(segments, source_duration=400, max_count=8)
    assert len(chosen) == 8
    assert any(segment.start_time >= 200 for segment in chosen)
    assert [segment.virality_score for segment in chosen] == sorted((s.virality_score for s in chosen), reverse=True)


def test_visual_first_shortlist_is_temporally_spread_and_retains_scene_proxies():
    from modules.candidate_engine import Candidate

    candidates = [
        Candidate(i, i * 12.0, i * 12.0 + 8.0, f"candidate {i}", 0.0, 0.0,
                  source_type="scene_change_proxy" if i in {1, 8, 15, 20} else "transcript")
        for i in range(1, 21)
    ]
    chosen = _visual_first_shortlist(candidates, max_size=8, scene_quota=2)
    assert len(chosen) == 8
    assert sum(candidate.source_type == "scene_change_proxy" for candidate in chosen) >= 2
    assert chosen[-1].start_time - chosen[0].start_time >= 150
    assert len({candidate.candidate_id for candidate in chosen}) == len(chosen)
