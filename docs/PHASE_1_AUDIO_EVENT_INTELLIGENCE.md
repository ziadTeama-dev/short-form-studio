# Phase 1 Milestone — Local Acoustic Signal Discovery

Date: 2026-10-22

## A. Architecture Changes

- Added `modules/audio_events.py`: a local FFmpeg PCM-stream scanner. It reads short mono 8 kHz windows and keeps memory bounded rather than loading the complete waveform.
- Output timestamps refer to the original source timeline. Event records contain type, start/end, heuristic strength, detector/provenance, and measurable RMS/peak features.
- Fused overlapping event evidence into existing transcript/scene candidates and introduced a limited `audio_event_proxy` candidate source for energy transitions when speech is absent.
- Added optional cache identity using source ID, file size, duration, and detector version; audio evidence is part of the candidate-analysis cache key.
- Added a Streamlit toggle and `--no-audio-event-analysis` CLI flag. Disabled or unavailable analysis fails soft into existing discovery paths.
- Restored `clarity` and `conflict` base weights already referenced by education/debate policies.

## B. Files Modified

- `modules/audio_events.py` — new PCM streaming detector and cache handling.
- `modules/candidate_engine.py` — event validation, candidate-window creation, and evidence fusion.
- `modules/gemini_analyzer.py` — prompt annotations, proxy coverage, and cache-key identity.
- `modules/pipeline.py` — shared UI/CLI integration and fail-soft processing.
- `modules/content_types.py` — scoring-weight repair.
- `app.py`, `cli.py` — opt-out controls.
- `tests/test_audio_events.py`, `tests/test_pipeline.py` — focused regression coverage.
- `README.md`, `CHANGELOG.md` — behavior and limitation documentation.

## C. Implemented Features

- Detects relative RMS rises, non-silent sharp energy drops, and sustained low RMS windows.
- Uses evidence labels such as `signal_heuristic` and `rms_window_heuristic_v1`.
- Uses timestamped acoustic windows in candidate review prompts without claiming a semantic event label.
- Creates a small number of temporally diverse acoustic-transition candidates when the source transcript is empty.

## D. Tests

- Focused tests cover threshold behavior, provenance, transcript-free candidate discovery, prompt evidence, cache-key invalidation, content-type weights, and pipeline opt-out.
- The synthetic media smoke test creates a 8-second MP4 with a deliberately louder audio interval; the detector found the expected `energy_spike` at 4.0–5.0 seconds and passed cache round-trip verification.
- Full test counts and command results are recorded in the final handoff.

## E. Real Verification

- Verified using synthetic FFmpeg-generated media only. No human-labeled or creator-provided recording was evaluated.
- The detector cannot identify laughter, cheering, screams, impacts, surprise, speaker intent, or emotion. Those require a semantic model and separate human-labeled evaluation.

## F. Performance

- Audio analysis is a single streaming decode at 8 kHz mono, uses bounded PCM buffers, and is cached for later runs.
- Runtime on representative long-form creator media has not yet been benchmarked. On first run, this adds an extra audio decode; disable it when the trade-off is not worthwhile.

## G. Remaining Work

- Add optional semantic sound-event model integration only after choosing an installable CPU-compatible model and validating labels/provenance.
- Sparse visual-motion follow-on is now implemented separately; see `PHASE_1_MULTIMODAL_SIGNAL_DISCOVERY.md` for the combined audio/visual milestone.
- Collect annotated audio/video slices before claiming quality improvements or calibrating event confidence.
