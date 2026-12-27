# Phase 2 — Story integrity and reversible boundary repair

Date: 2026-10-22

## Architecture changes

- Added `modules/story_integrity.py` as a deterministic, conservative layer between Gemini's final critique and the existing segment normalizer.
- The module validates transcript cue timestamps, detects candidate boundaries that cut through known transcript cues, and makes only small, bounded repairs when source timestamps support them.
- It does not claim to infer a complete story from timestamps or punctuation. Semantic completeness remains an uncalibrated Gemini estimate; missing evidence or ambiguous boundaries are marked `REVIEW`.
- If the model's own structured evidence explicitly says a necessary setup or payoff is missing, the segment is rejected even when the scalar story-completeness score is high.
- Original AI timestamps and repair actions are retained on the segment as `original_start_time`, `original_end_time`, and `boundary_repair_actions`. A user can restore the exact original boundaries from the candidate-review interface. Automatic repair does not run after the user edits the review interval.

## Files modified

- `modules/story_integrity.py` — deterministic transcript boundary validation, conservative repair, review/reject outcomes, and reversible report format.
- `modules/gemini_analyzer.py` — applies the validator after final critique; persists the result on each segment; sets the existing editorial decision to `REVIEW` or `REJECT` when appropriate.
- `app.py` — exposes the integrity outcome, flags, repair actions, and original timestamps in candidate review; adds restore-original-boundaries control; exports the audit fields in JSON/CSV manifests.
- `modules/pipeline.py` — includes integrity and repair provenance in the optional analytics ledger.
- `tests/test_story_integrity.py` — regression tests for split cues, continuation repair, ambiguous endings, missing evidence, rejected payoff, max-duration protection, reversible timestamps, and cache compatibility.
- `README.md`, `CHANGELOG.md` — documented phase status and constraints.

## Implemented behavior

- Start cuts inside a known speech cue are expanded only within a small time budget.
- End cuts inside a known speech cue are extended only within a small time budget.
- A continuation word at the opening can include one nearby preceding cue when the cue gap and total duration are safe.
- A following cue is appended only when the current text and adjacent cue provide a continuation signal. An uncertain unpunctuated ending is flagged for human review instead of absorbing unrelated speech.
- Clips exceeding the configured maximum preserve the selected ending and trim leading context, with an explicit review flag because this may remove setup.
- Missing timestamped transcript disables speech-boundary verification and produces review when evidence is insufficient; it is not automatically rejected solely because the transcript is absent.
- Explicitly incomplete stories continue to fail the existing hard quality gate.

## Tests and verification

- `pytest --collect-only` enumerated **523 tests across 49 files**.
- All 523 test cases passed across separated groups: 365 non-render-heavy tests; 134 framing-decision/intelligence, letterbox, and subject-detection tests; 10 framing-render tests; 4 video-engine tests; 5 combined per-shot/speaker-centering/video-processor tests; and all 5 v28 pacing/loudness render tests when split into smaller selected invocations.
- A single full-suite run exceeded a 300-second command timeout at approximately 55% without reporting a failure before termination. The all-at-once `tests/test_video_processor_v28.py` invocation also exceeded its timeout after partial progress, even though all five of its cases passed when run in smaller selections. Therefore, there is no successful one-shot full-suite result; verification is from the listed grouped runs.
- Python compilation for the modified modules, tests, CLI, and Streamlit app passed.
- No live Gemini request, human-annotated benchmark, or real creator-video quality evaluation was performed.

## Known limitations

- Word/cue timestamp alignment is only as accurate as the transcription backend.
- Text continuation rules are deterministic heuristics across Arabic and English; they are intentionally conservative and can still miss language-specific grammar.
- Visual-only story completeness still requires human review; a sampled frame or motion spike cannot prove setup/payoff or narrative causality.
- The original boundaries and repair notes are preserved, but this phase does not add a full multi-operation undo/redo stack for arbitrary timeline edits.
