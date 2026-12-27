from modules.gemini_analyzer import FinalAnalysis


def test_final_analysis_schema_accepts_zero_publishable_clips():
    result = FinalAnalysis.model_validate({
        "segments": [],
        "source_decision": "REJECT",
        "decision_reason": "No complete, evidence-backed moments were found.",
    })
    assert result.segments == []
    assert result.source_decision == "REJECT"
    assert "complete" in result.decision_reason


def test_editorial_decision_contract_exposes_all_four_states():
    schema = FinalAnalysis.model_json_schema()
    # The decision values are part of the structured model contract used by Gemini.
    serialized = str(schema)
    for decision in ("KEEP", "REVIEW", "REJECT", "INSUFFICIENT_EVIDENCE"):
        assert decision in serialized
