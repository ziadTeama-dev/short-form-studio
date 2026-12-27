# Phase 0 implementation audit and verification

Audit target: `youtube-to-short-form-clip-studio-release-a-updated` source archive supplied for this task.

## Before changes: implementation classification

### Implemented and usable in the existing project
- Shared orchestration used by Streamlit and CLI in `modules/pipeline.py`.
- Gemini structured candidate ranking/critique, source-candidate ID/timestamp validation, story-completeness scoring, and analysis cache in `modules/gemini_analyzer.py`.
- Transcript-led candidate windows plus conservative scene-change proxy candidates in `modules/candidate_engine.py`.
- Shot detection, subject tracking, framing decisions, padding fallback, and per-shot framing planning in `modules/video_processor.py` and `modules/framing/`.
- Burned-in caption rendering and SRT/VTT export; post-render strict media validation and advisory QC.
- Candidate-local transcript correction in `modules/transcript_edits.py`.

### Implemented internally but bypassed or inconsistently exposed
- AUTO per-shot framing existed in `process_clip()`, but `_render_one_clip()` replaced the pipeline's `auto` setting with the segment's legacy Gemini suggestion. This meant normal shared-pipeline renders usually did not invoke the per-shot AUTO planner.
- Scene-change proxy generation and visual-first analysis existed, but both source-preparation paths could fail before calling them if speech recognition did not produce a usable transcript.
- Jump-cut filters used a kept-segment list, but that edit mapping was not returned as a reusable timeline. SRT/VTT sidecars were written against the pre-cut source interval, which could drift after internal removals.

### Partially implemented
- Source rejection was implicit in errors and story-score filtering. `FinalAnalysis` required at least three segments, encouraging a minimum-size response rather than expressing a valid zero-clip result.
- Scene cuts could create candidate windows but did not by themselves prove a semantic action, emotional reaction, joke, or payoff. Video-only discovery remains evidence-limited when the visual frames are ambiguous.
- Output QC handled technical media checks and advisory warnings, but did not constitute a full visual proof of caption placement, narrative quality, or viewer comprehension.

### Missing or not verified as production-ready in this archive
- A full interactive multi-segment timeline editor with drag handles, undo/redo, waveform editing, and persistent project migrations.
- Semantic local audio-event detection for laughter, cheering, impacts, and crowd reactions; a scene cut/volume peak is not a semantic detector.
- Semantic visual-action detection beyond the existing sparse frame sampling, tracking/saliency heuristics, and Gemini visual review.
- Persistent creator-performance learning, authenticated social publishing, licensed stock-B-roll orchestration, and robust two-hour resumable processing.
- Calibrated editorial quality metrics based on a human-annotated real-media benchmark. Existing templates/metrics are not evidence of competitive quality by themselves.

## Phase 0 changes made

1. **AUTO reframing routing**
   - Pipeline now passes `reframing_strategy="auto"` through unchanged when AUTO is selected.
   - The AI suggestion is passed separately as a soft `reframing_hint` to the per-shot planner.
   - Hint presets influence camera-path dynamics but do not override evidence-driven crop/padding choices. Existing manual strategy overrides remain supported.

2. **Transcript-free preparation**
   - YouTube and local-upload preparation no longer reject a source solely because ASR/captions are absent or sparse.
   - Upload validation no longer requires an audio stream; output QC requires audio only when the source actually has audio.
   - Empty transcript is passed into the existing visual-first discovery path. If it cannot construct enough evidence-backed candidate windows, it fails with an actionable insufficiency message instead of fabricating a clip.

3. **Canonical Edit Decision List (EDL)**
   - Added `modules/edit_timeline.py` with versioned, serializable source-to-output segments, explicit removed intervals, mapping in both directions, and cue remapping.
   - `ProcessClipResult` now returns the EDL for both linear clips and jump-cut clips.
   - SRT/VTT sidecars are mapped to the final output timeline when an EDL is available; the EDL is exported alongside clips as `.edl.json` and included in the ZIP export bundle/manifest.
   - Burned-in captions remain rendered against source timestamps before the same retained-frame selection is applied, which preserves their timing across the cuts. Overlays/B-roll are represented in the schema but not yet implemented as rendering features.

4. **Explicit editorial decisions and zero accepted clips**
   - Structured output now supports `KEEP`, `REVIEW`, `REJECT`, and `INSUFFICIENT_EVIDENCE`, including source-level decisions and an explanation.
   - A zero-segment final critique is schema-valid. Source rejection and empty final results surface the model's reason; the pipeline does not pad the list to three clips.
   - The review UI marks `REVIEW` candidates for human attention. Story-incomplete clips remain blocked from publication.

## Verification performed

- Full automated suite: `python -m pytest -q` completed with exit code `0`; all **494 collected tests** passed after the final timeline-boundary correction.
- Targeted Phase 0 regression suite also passed: EDL mapping/round-trip and boundary tests, zero-clip decision-schema tests, shared-pipeline AUTO-routing and transcript-free tests, transcript fallback tests, framing-route tests, and Gemini prompt-format tests (**59 tests**).
- Python compilation: `python -m compileall -q modules app.py cli.py tests` passed. CLI startup smoke check: `python cli.py --help` exited `0`.
- No external Gemini call, YouTube download, or human-rated source-video comparison was performed in this environment. No benchmark lift or real-media editorial-quality improvement is claimed.

## Known limitations after Phase 0

- Transcript-free discovery still relies on the available shot boundaries, sparse visual samples, and Gemini visual inspection. Semantic audio events and dedicated action detectors belong to Phase 1.
- EDL schema reserves speed, overlay, and B-roll concepts, but speed changes, B-roll insertions, and overlay rendering are not yet exposed as edit operations.
- Sidecar cue remapping is deterministic; a word-level cue that straddles a removed gap can be clipped into more than one retained fragment. These cases should be reviewed in real-media testing.
- Existing upper duration limits and synchronous job lifecycle remain; long-form chunking/resume/cancel are not addressed by Phase 0.
