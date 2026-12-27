# Phase 7 — Synchronized Multitrack Playback Preview

## A. Architecture changes

The multitrack component now hosts a native HTML5 video preview that shares the editor's time axes. The preview is a low-resolution MP4 built on demand using the existing `create_candidate_preview()` / FFmpeg montage path. It is served through Streamlit's local media manager and referenced by URL, not copied into the component payload as base64.

Playback in final-output order is mapped through the active ordered source ranges. The source-time lanes seek to the corresponding output time for retained ranges; the output-order lane seeks directly by final output time. The current caption display follows the mapped source time. An edit signature includes candidate bounds and ordered ranges; if it changes, the old proxy is invalidated rather than labelled as current.

A real FFmpeg integration test found and fixed an existing missing `run_command` import in `modules/pipeline.py`, which prevented candidate preview creation when that path was executed.

## B. Files modified

- `app.py` — added the **Build synchronized preview** action, signature invalidation, local media registration, and preview arguments to the existing timeline component.
- `modules/pipeline.py` — imported `run_command` for the existing candidate-preview implementation.
- `modules/timeline_component.py` — added `register_streamlit_media_url()` with fail-soft behaviour when a file or Streamlit runtime is unavailable; forwards preview URL and signature to the component.
- `components/multitrack_timeline/index.html` — added the video playback surface, source/output clock, live caption area, and responsive preview layout.
- `components/multitrack_timeline/timeline_logic.js` — added pure source-time/output-time mapping for the current segment order.
- `components/multitrack_timeline/timeline_editor.js` — synchronized video playback and playhead, live captions, click-to-seek, URL invalidation, and post-drag click handling.
- `tests/fixtures/multitrack_component_harness.cjs` and `tests/test_multitrack_component.py` — expanded the JavaScript DOM harness to exercise playback mapping and source/output click-to-seek.
- `tests/test_timeline_preview_sync.py` — added media registration, contract, and real FFmpeg integration coverage.
- `README.md`, `CHANGELOG.md`, `PHASE_6_MULTITRACK_TIMELINE.md`, and this report — updated usage and verification notes.

## C. Implemented features

- On-demand creation of a low-resolution preview of the exact current edit ranges and output order.
- Video playback synchronized with the source-video, waveform, caption, and output-order playheads.
- Click-to-seek from retained source-time ranges to the corresponding timestamp in the assembled preview, including reordered ranges; click-to-seek from output order by final-time position.
- Live caption readout that is determined from source-timestamped cues and the output-to-source map.
- Cache invalidation based on bounds/ranges/order, avoiding display of a stale preview after edits.
- Graceful fallback: when Streamlit's media manager is not available, the regular editing timeline remains usable and explains that synchronized preview is unavailable.
- The original source remains unchanged. This proxy is for review only; final export continues through the shared render/EDL workflow.

## D. Tests

Focused command:

```bash
pytest -o addopts='' -q tests/test_multitrack_component.py tests/test_timeline_preview_sync.py
```

Result: **11 passed**, including a real FFmpeg test that creates synthetic audio/video, assembles source ranges `[7, 12]` then `[0, 4]`, probes the result as a 9-second preview within tolerance, and verifies that the original source file's bytes did not change.

The preview/timeline/render integration group passed **117 tests**. Other completed independent groups passed 109 core/discovery tests, 174 framing-decision tests, 64 other-media tests, 74 CLI/caption/YouTube retry tests, and 3 editorial-benchmark tests. The three `TestPaddedFilterString` cases, seven remaining `test_framing_render.py` cases, and five `test_video_processor_v28.py` cases passed in individual or small-group runs. Across the repository's **556 collected test nodes**, every node produced a passing result in a completed run, but larger combined pytest invocations exceeded their time limit; this is not claimed as a one-shot full-suite pass.

Also verified:

```bash
python -m compileall -q app.py cli.py modules tests/test_timeline_preview_sync.py
node --check components/multitrack_timeline/timeline_logic.js
node --check components/multitrack_timeline/timeline_editor.js
python cli.py --help
```

All four commands exited successfully.

## E. Real verification

- FFmpeg built a proxy from a synthetic source and two non-chronological ranges. `ffprobe` confirmed approximately 9 seconds of output (tolerance 0.35 seconds); the original source file remained byte-identical.
- The real JavaScript component handlers were exercised using the repository's Node-based DOM harness. It checked playback time → source time, source time → output time, source-lane seeking, output-lane seeking, and the outgoing Streamlit component protocol.
- Python-side tests covered local media manager registration using a fake manager and graceful fallback when there is no Streamlit runtime.
- **Not verified in this execution environment:** actual browser playback through a live Streamlit server. The `streamlit` package is not installed here, so its media server/iframe round-trip could not be smoke-tested. No real creator video and no live Gemini request were used.

## F. Performance and cost

- Preview rendering is opt-in and happens only when the user presses **Build synchronized preview**. The proxy uses the existing FFmpeg path at 360×640, H.264 ultrafast/CRF 28, AAC 64 kbps, and is reused for the same cached edit signature when available.
- No extra Gemini/API call, GPU requirement, or new Python dependency was introduced. Playback synchronization runs client-side; only user edits are sent through the component protocol.
- The preview is intentionally lower resolution than final export and must not be represented as the final render.

## G. Remaining work

- Run `streamlit run app.py` in the normal project environment and smoke-test **Build synchronized preview**, play/pause, seeking from source and output lanes, editing while paused, and timeline Undo/Redo.
- Export a real creator clip and jointly inspect MP4, SRT, VTT, `.edl.json`, and manifest timing after both chronological and reordered edits.
- Verify browser-specific media URL handling against the exact pinned Streamlit version in the project's requirements; the runtime was unavailable for a real server test here.
- Confirm story integrity after reordering. Time mapping is deterministic, but correct time mapping alone cannot guarantee setup/payoff or narrative coherence.
