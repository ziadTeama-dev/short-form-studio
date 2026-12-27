from modules.story_integrity import repair_story_boundaries
from modules.gemini_analyzer import ViralSegment, _refine_boundaries


def test_boundary_repair_expands_partial_cue_and_preserves_reversal_data():
    report = repair_story_boundaries(
        10.8, 19.2,
        [
            {"start": 10.0, "duration": 1.5, "text": "The real beginning is here"},
            {"start": 18.0, "duration": 2.0, "text": "and this is the complete conclusion."},
        ],
        40,
        original_start_time=10.8,
        original_end_time=19.2,
        story_complete=True,
        story_completeness_score=92,
        min_duration=1,
    )
    assert report.repaired_start == 10.0
    assert report.repaired_end == 20.0
    assert report.changed
    assert report.decision in {"KEEP", "REVIEW"}
    assert len(report.repair_actions) == 2
    payload = report.to_dict()
    assert payload["original_start"] == 10.8
    assert payload["original_end"] == 19.2
    assert payload["reversible"] is True


def test_opening_continuation_expands_to_nearby_prior_cue():
    report = repair_story_boundaries(
        5.0, 15.0,
        [
            {"start": 3.0, "duration": 1.8, "text": "I didn't expect it to happen"},
            {"start": 5.0, "duration": 1.5, "text": "because everything looked normal."},
            {"start": 8.0, "duration": 2.0, "text": "Then the room went silent."},
        ],
        30,
        story_complete=True,
        story_completeness_score=90,
        min_duration=1,
    )
    assert report.repaired_start == 3.0
    assert any("continuation word" in action for action in report.repair_actions)
    assert "opening_may_be_mid_thought" not in report.issues


def test_ending_continuation_expands_only_when_adjacent_text_supports_it():
    report = repair_story_boundaries(
        10.0, 12.9,
        [
            {"start": 10.0, "duration": 1.0, "text": "I wanted to leave because"},
            {"start": 12.95, "duration": 1.0, "text": "the show was almost over."},
        ],
        25,
        story_complete=True,
        story_completeness_score=91,
        min_duration=1,
    )
    assert report.repaired_end == 13.95
    assert any("following cue" in action for action in report.repair_actions)


def test_ambiguous_unpunctuated_end_is_reviewed_not_expanded_into_unrelated_sentence():
    report = repair_story_boundaries(
        10.0, 12.8,
        [
            {"start": 10.0, "duration": 2.5, "text": "That was the result we wanted"},
            {"start": 12.9, "duration": 1.1, "text": "Separately, the next topic was budgeting."},
        ],
        30,
        story_complete=True,
        story_completeness_score=90,
        min_duration=1,
    )
    assert report.repaired_end == 12.8
    assert "ending_completeness_uncertain" in report.issues
    assert report.decision == "REVIEW"


def test_no_transcript_is_reviewed_when_evidence_is_insufficient():
    report = repair_story_boundaries(
        4.0, 14.0, [], 20,
        story_complete=True,
        story_completeness_score=88,
        opening_evidence="Not provided",
        setup_evidence="Not provided",
        payoff_evidence="Not provided",
    )
    assert report.decision == "REVIEW"
    assert "transcript_unavailable_boundary_checks_limited" in report.issues


def test_incomplete_story_remains_a_hard_reject():
    report = repair_story_boundaries(
        4.0, 14.0,
        [{"start": 4.0, "duration": 10.0, "text": "This never reaches the conclusion"}],
        30,
        story_complete=False,
        story_completeness_score=61,
        min_duration=1,
    )
    assert report.decision == "REJECT"
    assert "ai_story_completeness_below_threshold" in report.issues


def test_duration_cap_preserves_ending_and_records_context_trim():
    report = repair_story_boundaries(
        0, 110, [], 120,
        max_duration=90,
        min_duration=1,
        story_complete=True,
        story_completeness_score=91,
        opening_evidence="opening event at 0 seconds",
        setup_evidence="setup at 30 seconds",
        payoff_evidence="payoff at 110 seconds",
    )
    assert report.repaired_end == 110.0
    assert report.repaired_start >= 20.0
    assert report.repaired_end - report.repaired_start <= 90
    assert "duration_cap_trimmed_leading_context" in report.issues
    assert report.decision == "REVIEW"


def test_pipeline_refinement_persists_report_and_marks_uncertainty_for_review():
    segment = ViralSegment(
        source_candidate_id=7, start_time=1.2, end_time=9.0,
        virality_score=85, hook_score=80, retention_score=80,
        emotional_score=75, value_score=80, visual_score=60,
        context_score=82, story_completeness_score=92, story_complete=True,
        shareability_score=80, title="A complete story", hook="A truthful hook",
        caption="A caption", cta="Follow for more", reason="Evidence-based clip",
    )
    transcript = [
        {"start": 1.0, "duration": 2.5, "text": "we all started together and reached the finish."},
        {"start": 8.8, "duration": 1.5, "text": "and everyone celebrated the result."},
    ]
    refined = _refine_boundaries([segment], transcript, 12)
    assert len(refined) == 1
    item = refined[0]
    assert item.original_start_time == 1.2
    assert item.original_end_time == 9.0
    assert item.start_time == 1.0
    assert item.end_time == 10.3
    assert item.boundary_repair_actions
    assert item.story_integrity_decision in {"KEEP", "REVIEW"}


def test_old_cached_segment_payload_remains_backward_compatible():
    old_payload = {
        "source_candidate_id": 1, "start_time": 10, "end_time": 30,
        "virality_score": 80, "hook_score": 80, "retention_score": 80,
        "emotional_score": 70, "value_score": 80, "visual_score": 70,
        "context_score": 85, "story_completeness_score": 90, "story_complete": True,
        "shareability_score": 80, "title": "Old cached clip", "hook": "Hook text",
        "caption": "Caption text", "cta": "Follow", "reason": "Prior version cache",
    }
    segment = ViralSegment.model_validate(old_payload)
    assert segment.boundary_repair_actions == []
    assert segment.original_start_time is None
    assert segment.story_integrity_decision == "REVIEW"


def test_explicitly_missing_payoff_rejects_even_if_model_score_is_high():
    report = repair_story_boundaries(
        10.0, 20.0,
        [{"start": 10.0, "duration": 10.0, "text": "The story setup begins here."}],
        35,
        story_complete=True,
        story_completeness_score=94,
        opening_evidence="Opening line at 10s",
        setup_evidence="Setup is established at 12s",
        payoff_evidence="No payoff; the outcome occurs after the clip.",
        min_duration=1,
    )
    assert report.decision == "REJECT"
    assert "required_story_component_reported_missing" in report.issues


def test_missing_evidence_fields_trigger_review_not_false_certainty():
    report = repair_story_boundaries(
        10.0, 20.0,
        [{"start": 10.0, "duration": 10.0, "text": "The clip starts with a statement."}],
        35,
        story_complete=True,
        story_completeness_score=90,
        opening_evidence="A statement begins at 10s",
        setup_evidence="Not provided",
        payoff_evidence="Outcome not verified",
        min_duration=1,
    )
    assert report.decision == "REVIEW"
    assert "story_evidence_fields_unavailable" in report.issues


def test_short_clip_is_rejected_instead_of_silently_padded():
    report = repair_story_boundaries(
        5.0, 11.0,
        [{"start": 5.0, "duration": 6.0, "text": "A short but complete answer."}],
        20,
        story_complete=True,
        story_completeness_score=90,
    )
    assert report.decision == "REJECT"
    assert "clip_below_minimum_duration" in report.issues
    assert report.repaired_end - report.repaired_start == 6.0
