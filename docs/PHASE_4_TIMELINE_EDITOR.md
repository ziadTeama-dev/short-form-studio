# Phase 4 — Non-destructive multi-segment timeline editor

Date: 2026-10-22

## A. Architecture changes

- Added `modules/timeline_editor.py` for validating and serializing source-time ranges, splitting/trimming/removing/moving timeline pieces, constructing canonical EDLs, composing source→montage→final mappings, and using FFmpeg to assemble temporary montages.
- Extended the shared `_render_one_clip` path. When a candidate has custom `edit_ranges`, it creates a temporary montage in a temporary directory, remaps transcript cues and shot boundaries into montage time, invokes the existing `process_clip` pipeline, and composes the returned post-processing EDL back to original source time. The montage is deleted after rendering.
- The final `.edl.json` and SRT/VTT sidecars use original-source timestamps and final-output timestamps consistently. Cover extraction for timeline edits uses the source interval that opens the final output.
- Increased project SQLite schema to version 2 by adding `candidates.edit_ranges_json`. Existing version-1 databases migrate by `ALTER TABLE`; timeline choices are persisted and restored with saved candidates.
- Added timeline controls to the existing Streamlit review card. This is an extension of the current application; it is not a replacement UI.

## B. Files modified

- `app.py` — timeline editor controls, preview signature keyed to selected ranges, undo/redo stacks, warning for non-chronological output order, and persistence of edit ranges.
- `modules/timeline_editor.py` — new timeline editing/validation/EDL/montage helpers.
- `modules/pipeline.py` — temporary montage render route, transcript and shot-boundary remapping, EDL composition, source-relative cover-frame selection, preview rendering, and analytics provenance.
- `modules/project_store.py` — SQLite schema v2, version migration, save/load/restore of timeline ranges.
- `tests/test_timeline_editor.py` — new pure, SQLite-adjacent, FFmpeg, and shared-render-path integration tests.
- `tests/test_project_store.py` — timeline-persistence and schema-migration coverage.
- `README.md`, `CHANGELOG.md` — usage, limits, verification, and caveats.

## C. Implemented functionality

- Split one candidate into multiple retained source intervals.
- Trim a selected interval, remove an interval, reorder intervals using controls, reset to the full candidate, undo, and redo.
- Preserve original source media; interval edits are represented as data and assembled only into a disposable FFmpeg montage during preview/render.
- Require at least 0.25 seconds for each piece, reject overlapping source ranges to avoid accidental duplicate dialogue, and require 8–90 seconds of retained material before the existing render pipeline runs.
- Warn when output order differs from source chronology. This is creator-directed editing, not an AI claim that the reordered story remains semantically complete.
- Remap transcript cues into montage time for caption rendering, then map them back through the composed EDL for sidecars.
- Persist edits with SQLite-backed projects. Existing project databases are migrated without replacing the original project/source records.

## D. Tests

Focused command:

```bash
pytest -q -o addopts='' tests/test_timeline_editor.py tests/test_project_store.py tests/test_edit_timeline.py tests/test_pipeline.py tests/test_video_processor.py tests/test_transcript_edits.py tests/test_cli.py
```

Result: **60 passed in 2.78 seconds**.

Full suite:

```bash
pytest -q
```

`pytest --collect-only -q` counted **536 tests** across 51 test files. The full run reached 100% and exited with code 0; no failures or errors were printed.

Also passed:

```bash
python -m compileall -q app.py modules tests
```

## E. Real verification and limits

- FFmpeg created an actual synthetic source video with video and audio streams; the timeline assembler produced an approximately 8-second montage from two separated source intervals and retained both streams.
- A shared-render-path integration test verified the montage file exists while the render call runs, transcript cues were remapped (e.g. source second 9 to montage second 5), the output EDL maps back to original source time, SRT/VTT cues land on the final output timeline, and the temporary montage is removed after processing.
- The integration test mocks the final `process_clip` encoder call, so this phase does **not** claim an end-to-end final export rendered from the edited montage in the integration test itself. The existing repository's video-processing tests did pass as part of the full suite.
- `streamlit` is specified in `requirements.txt` but is not installed in this execution environment. Therefore, Streamlit widget interaction, browser playback, and undo/redo usability were not smoke-tested interactively; only source compilation, helper tests, persistence tests, and pipeline-level tests ran here.
- No live Gemini call, YouTube download, or user-supplied real video was used in this phase.

## F. Performance

- The focused regression set completed in 2.78 seconds in this environment.
- Montage assembly decodes and re-encodes retained intervals with CPU H.264/AAC settings. This adds render time and temporary disk I/O proportional to kept material; it is only run for candidates with custom multi-segment edits, not for untouched linear clips.
- Temporary montage files are written under the configured `TEMP_DIR` and cleaned after the render call, including error paths covered by Python's `finally` cleanup.

## G. Remaining work

- Install project requirements and manually smoke-test Streamlit controls and browser video playback.
- Complete a full real-media render of an edited multi-segment candidate, inspect its final MP4/SRT/VTT/EDL together, and manually assess story continuity after reordered intervals.
- Add an actual waveform/caption-track visualization and richer keyboard/drag interactions; current editing uses timed controls and buttons rather than a draggable graphical waveform.
- Add explicit visual undo-history persistence across application restarts if that is desired. The current timeline edit state persists; undo/redo stacks are session-local.
- Human evaluation remains required for narrative coherence, especially after source-order changes.
