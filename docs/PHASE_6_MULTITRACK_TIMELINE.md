# Phase 6 — Interactive Multi-Track Timeline

## A. Architecture changes

Added a small static Streamlit custom component served from the repository at `components/multitrack_timeline/`. It uses plain HTML/SVG/JavaScript and does not add a frontend framework or remote asset dependency. The component sends edits back through the Streamlit component protocol; Python validates every edit against the current timeline revision before committing it to the existing timeline undo/redo history.

## B. Files changed

- `modules/timeline_component.py` — lazy component declaration, bounded waveform/caption payload preparation, and stale-revision/range validation.
- `components/multitrack_timeline/index.html` — local component shell, lane legend, accessibility labels, and responsive styling.
- `components/multitrack_timeline/timeline_logic.js` — pure bounded trim/move/reorder operations reused by the frontend and testable with Node.
- `components/multitrack_timeline/timeline_editor.js` — source-time ruler, retained/removed video lane, RMS waveform, caption lane, output-order lane, drag-to-trim/move, and drag-to-reorder interactions.
- `app.py` — integrated the component in the existing Waveform & caption track panel and connected accepted changes to the existing timeline commit/undo/redo flow.
- `tests/test_multitrack_component.py` — revision safety, range validation, output order, local asset wiring, JavaScript syntax, pure-logic tests, and a mocked-DOM interaction test.
- `tests/fixtures/multitrack_component_harness.cjs` — executes the real component JavaScript with a minimal DOM shim and checks that trim/reorder emit Streamlit value messages.
- `README.md`, `CHANGELOG.md`, and this report.

## C. Implemented behaviour

- The video lane shows retained source intervals in distinct colors and shows unselected gaps as removed.
- Dragging a retained interval's left or right handle trims it on the source time axis. Each piece retains at least 0.25 seconds and stays within the candidate's bounds.
- Dragging the body shifts a piece only inside its available neighbouring source-time gap, preventing overlap with other retained intervals.
- The audio lane draws relative RMS amplitude samples from the existing cached FFmpeg waveform. Amplitude remains an acoustic visualization, not a semantic event detector.
- The caption lane positions timestamped cues against the same source axis and dims cues omitted by the current edit.
- The output-order lane displays the actual concatenation order; dragging an output block changes the list order while leaving source timestamps intact.
- Python validates changes before they enter the session timeline history. Stale events from a prior revision, overlapping intervals, out-of-bounds edits, and no-op payloads are ignored.
- The original media remains immutable. The existing montage + EDL render path remains responsible for final video/audio assembly and subtitle time mapping.

## D. Tests

Command executed:

```bash
pytest -o addopts='' -q tests/test_multitrack_component.py tests/test_timeline_editor.py tests/test_waveform.py tests/test_transcript_edits.py tests/test_project_store.py tests/test_pipeline.py tests/test_cli.py
```

Result: the selected group passed **70 tests in 3.59 seconds**. The suite exercises Python validation, JS trim/reorder constraints via Node, and existing render/timeline regression tests. `node --check` passed for both JavaScript files, `python -m compileall -q app.py cli.py modules` passed, and `python cli.py --help` exited successfully. `pytest --collect-only` reports 551 tests.

The other non-`video_processor_v28` tests passed in completed groups totaling 546 tests, including 10 real FFmpeg framing/render tests. The five tests in `test_video_processor_v28.py` have passing results across partial and isolated test runs, but a one-shot invocation repeatedly timed out after printing three or four progress dots. Therefore, I do not claim that `pytest` over the entire project completed successfully in one run; sequential behaviour of that real-render test module needs further investigation.

This execution environment does not have Streamlit, a browser automation package, jsdom, or a GUI browser installed. As a result, the actual browser pointer/drag interactions and Streamlit iframe message round-trip could not be smoke-tested end-to-end here. The JavaScript syntax and Python-side acceptance rules were tested independently.

## E. Real verification

- Verified syntax of both actual JavaScript files with Node, exercised the pure-JS trim/move/reorder helpers, and used a mocked DOM harness to execute the actual component event handlers and confirm that trim and reorder send the expected Streamlit component messages.
- Verified Python acceptance for current/stale revisions, no-op changes, overlapping segments, out-of-bounds segments, and non-chronological output order.
- Existing FFmpeg/timeline tests in the focused group passed; no new claim is made about rendering a creator's real video from this component.
- The browser UI itself still needs a local smoke test with requirements installed.

## F. Performance and cost

No new Python package, API call, or GPU requirement was added. The component receives the already cached waveform samples; it does not decode audio itself. SVG rendering is bounded to the current candidate, with at most 90 caption cues drawn for the visual lane. Any waveform decoding uses the existing 180-second interval cap and cache.

## G. Remaining work

- Perform a local Streamlit browser smoke test: drag handles, reorder output blocks, Undo/Redo, reopen a saved project, and export MP4/SRT/VTT/EDL together.
- Diagnose why the real-FFmpeg `test_video_processor_v28.py` module times out when run as one file, despite its five test nodes passing in individual/partial runs.
- Phase 7 adds an on-demand low-resolution playback proxy with synchronized source/output playheads and click-to-seek in the component; see `docs/PHASE_7_SYNCED_TIMELINE_PREVIEW.md`. A real Streamlit browser smoke test is still needed.
- The component is intentionally a compact timeline, not a full nonlinear editor: no keyframes, ripple editing, multiple audio tracks, or frame-accurate sub-frame handles yet.
- Because a full source chronology reorder can change the narrative, review the final export for setup/payoff continuity before publishing.
