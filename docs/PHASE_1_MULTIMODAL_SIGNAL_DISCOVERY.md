# Phase 1 — Local Audio + Sparse Visual Signal Discovery

Date: 2026-10-22

## A. Architecture Changes

- Kept discovery inside the existing `candidate_engine` → `gemini_analyzer` → shared pipeline rather than adding a second application or a separate ranking stack.
- Local audio processing streams mono 8 kHz PCM in bounded windows and emits RMS/peak changes. Sparse visual processing streams grayscale frames sampled at 1 FPS, scales to 160×90, and computes optical flow between adjacent samples.
- Both detectors produce source-timestamped records with explicit provenance and uncalibrated heuristic scores. Signal-only candidates are evidence proxies; neither detector assigns semantic labels such as laughter, cheering, action, reaction, impact, or emotion.
- Evidence contributes to candidate prompts, local prefilter signals, and the analysis cache identity. Audio analysis remains enabled by default but has an opt-out; visual motion is experimental and disabled by default.
- Optional processing fails soft. Missing OpenCV, FFmpeg decode failures, or detector errors do not block standard transcript/scene discovery.

## B. Files Modified

- `modules/audio_events.py` — streaming RMS/peak window detector and JSON cache.
- `modules/visual_events.py` — sparse optical-flow detector, motion-spike thresholds, and cache.
- `modules/candidate_engine.py` — validated signal provenance, bounded acoustic/visual proxy candidates, evidence fusion, and signal-aware sorting.
- `modules/gemini_analyzer.py` — signal-specific prompt cautions, cache identity, candidate proxy coverage, and prefilter integration.
- `modules/pipeline.py` — shared pipeline integration, opt-in visual pass, cache paths, progress logging, and fail-soft behavior.
- `app.py`, `cli.py` — explicit controls for the optional visual pass and audio opt-out.
- `modules/content_types.py` — repaired existing `clarity` and `conflict` base score dimensions.
- `tests/test_audio_events.py`, `tests/test_visual_events.py`, `tests/test_pipeline.py`, `tests/test_cli.py` — local/synthetic tests and integration wiring checks.
- `README.md`, `CHANGELOG.md` — operational controls and limits.

## C. Implemented Features

- Audio: timestamped `energy_spike`, `energy_drop`, and sustained `near_silence` heuristics; a bounded `audio_event_proxy` candidate path for sufficiently strong energy changes even with no transcript.
- Visual: timestamped `motion_spike` heuristics based on sparse optical-flow magnitude; a bounded `visual_motion_proxy` candidate path that can supplement transcript and scene-change candidates.
- Existing candidates can be annotated with overlapping signal measurements. Candidate notes include event time, detector provenance, a heuristic strength, and explicitly unknown semantic cause.
- Signal records affect the analysis-cache key so changes to the analyzed signal evidence invalidate previous candidate-ranking results.
- Audio analysis can be disabled in Streamlit or via `--no-audio-event-analysis`; visual motion is disabled by default and can be enabled in Streamlit or via `--visual-motion-analysis`.

## D. Tests

Commands run after integration:

```bash
python -m compileall -q modules app.py cli.py tests
python -m pytest -o addopts='' -q tests/test_visual_events.py tests/test_audio_events.py tests/test_creator_brief_and_discovery.py tests/test_candidate_segmentation.py tests/test_analysis_cache.py tests/test_pipeline.py tests/test_cli.py
```

- Focused multimodal/CLI/pipeline group: **79 passed** on the integrated implementation.
- Across the final grouped verification, all **511 collected test cases** were exercised in smaller groups because a monolithic run exceeded the command time limit: 265 passed in the candidate/caption/editorial group; 167 passed plus 8 subtests in the pipeline/QC/reframing group; 63 passed in framing intelligence/video-engine/video-processor tests; 10 passed in render tests; 1 passed in per-shot render integration; and all 5 `test_video_processor_v28.py` cases passed individually after their combined invocation timed out.
- The timeout is documented rather than represented as one successful full-suite invocation.
- Synthetic FFmpeg audio test: a deliberate louder interval was detected at the expected source time and the JSON cache round trip matched.
- Synthetic FFmpeg visual test: a white rectangle moved between positions on a static background; the sparse optical-flow detector emitted a `motion_spike` in the expected transition interval and passed cache round-trip verification.
- `compileall` passed. The prior release's other test files have been run in grouped and individual commands because a single monolithic test invocation exceeded the command time limit. That monolithic invocation is not claimed as a complete run for this milestone.

## E. Real Verification

- Verified audio and visual timing behavior using generated synthetic MP4 files, including actual FFmpeg decoding and OpenCV optical-flow calculation.
- The pipeline/CLI option behavior was tested with mocked network, Gemini, download, and render dependencies.
- No real creator-provided video, human-labeled editorial dataset, or live Gemini request was used in this milestone. Therefore, no improvement in human keep-rate, virality, action understanding, or clip quality is claimed.

## F. Performance and Costs

- Audio analysis streams 8 kHz mono PCM in bounded windows and is cached. It adds a first-run audio decode.
- Visual analysis streams low-resolution grayscale frames at 1 FPS and calculates flow on 160×90 images. It is opt-in because it adds another video decode and CPU work; decoded frames are not retained as a full-video array.
- Representative long-form runtime, CPU/RAM peak, and API-cost impact have not yet been benchmarked. These local heuristic detectors add no external model/API call.

## G. Remaining Work

- Add optional semantic audio-event detection only after selecting a compatible CPU-capable model and validating labels against human annotations.
- Extend visual work beyond motion intensity with optional subject/object/action detectors, retaining detector provenance and confidence calibration.
- Add true multimodal temporal event fusion using labeled content slices; currently audio and visual signals are heuristic discovery features, not reliable event semantics.
- Continue with editorial story-integrity validation and boundary-repair evaluation, then the interactive editor. Long-form job recovery and performance benchmarking remain open.
