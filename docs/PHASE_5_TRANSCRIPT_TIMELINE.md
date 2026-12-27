# Phase 5 — Transcript-driven phrase editing and waveform review

Date: 2026-10-22

## A. Architecture changes

- Extended `modules/transcript_edits.py` with timed cue grouping, filtering cues against currently retained source ranges, and safe interval subtraction. Phrase grouping uses cue punctuation and timestamps only; it does not generate missing text or claim to understand sentence meaning.
- Added `modules/waveform.py`, a bounded FFmpeg-backed relative RMS envelope extractor. It reads only the selected source interval, limits requests to 180 seconds, returns low-volume visualization data, uses no additional Python package, and explicitly does not infer speech, emotion, or semantic events from amplitude.
- Extended the existing Streamlit candidate review card. A waveform/caption-track expander shows a cached source-time amplitude preview and marks transcript cues as kept or removed. The transcript editor now distinguishes caption-text correction from phrase removal.
- Selecting one or more transcript phrases subtracts those source intervals from the candidate's existing timeline ranges. The existing montage/EDL/render path then removes both picture and audio, and the canonical EDL omits cut transcript cues and remaps retained cues to final output time. The source file and source transcript remain unchanged.
- Phrase removal reuses the existing timeline Undo / Reset controls and project persistence. Current timeline ranges remain the saved edit state. Waveforms are cached by source path, file modification time, and candidate boundaries.

## B. Files modified

- `app.py` — waveform caching; waveform and caption-track display; phrase selection and cut controls; log event for phrase cuts.
- `modules/transcript_edits.py` — `cues_overlapping_ranges`, `group_transcript_cues`, and `subtract_intervals_from_ranges`.
- `modules/waveform.py` — new bounded FFmpeg waveform-envelope extraction.
- `tests/test_transcript_edits.py` — tests for grouping, retained cue filtering, removal interval splitting, and EDL caption mapping.
- `tests/test_waveform.py` — new validation, bounds, and synthetic FFmpeg waveform tests.
- `README.md`, `CHANGELOG.md` — operating instructions and verification caveats.

## C. Implemented functionality

- Inspect a relative-RMS waveform for the currently selected candidate interval.
- Inspect timed captions in source time and see whether each cue overlaps retained timeline material.
- Select timed phrases for removal from the rendered picture and audio.
- Preserve source timestamps and cue text for auditability; do not silently alter the source transcript.
- Apply a small default 80 ms pad around selected phrase intervals to reduce clipped word edges.
- Discard leftover timeline fragments shorter than 250 ms and cap output to 30 pieces, preventing accidental click-like fragments or uncontrolled timeline growth.
- Correct recognized words separately using the existing time-preserving cue editor. Text correction affects captions/sidecars; it does not fabricate replacement spoken audio.
- Restore phrase cuts via Undo or Reset to full clip. Persistent project saving continues to use the existing saved timeline ranges.

## D. Tests

- Collected suite size: **545 tests across 52 test files**.
- Phase 5 and shared-render regression group: **65 passed in 2.97 seconds** (`test_transcript_edits.py`, `test_waveform.py`, `test_timeline_editor.py`, `test_project_store.py`, `test_pipeline.py`, `test_video_processor.py`, `test_cli.py`).
- Additional completed groups: 139 passed (caption/subtitle/story/QC/audio), 72 passed (candidate discovery, cache, core), 114 passed (framing decision and intelligence), 43 passed (creator brief/editorial/Gemini timeout/letterbox), 57 passed (transcript, output naming, per-shot integration/reframing), and 40 passed plus 8 subtests (thumbnail, transcript fallback, video engine, visual events, YouTube retry/validation).
- Five existing v28 render tests passed when run one by one with filters.
- The existing `tests/test_framing_render.py` printed all **10 tests as passed**, but its pytest process did not exit before the 120-second execution timeout. A one-shot full-suite run also exceeded the 180-second environment limit around 52% progress, without printing a failing assertion. Therefore there is **no clean one-shot full-suite exit code** to claim, even though separated test cases showed passing assertions.
- `python -m compileall -q app.py modules tests` passed; `python cli.py --help` passed.

## E. Real verification and limitations

- An actual synthetic MP4 with a known high/low audio-energy interval was generated locally through FFmpeg. The waveform extractor returned source-timestamped bins normalized to the observed peak, with higher relative amplitude in the known louder interval.
- A real EDL mapping test verified that a cue inside a removed phrase is omitted and a later retained cue maps to the new output time. Synthetic montage tests in the shared project test suite also passed previously/currently.
- `streamlit` is not installed in the execution environment. The Streamlit widget interactions/browser chart were source-compiled but not manually clicked or browser-rendered here.
- No real creator video, live Gemini request, live YouTube download, or human judgment of narrative continuity was performed.

## F. Performance and safety

- Waveform extraction runs only over the candidate interval when the expander requests it; results are cached for 15 minutes (up to 24 cache entries).
- Default extraction uses mono PCM at 8 kHz and an 8-bin-per-second envelope. The maximum requested interval is 180 seconds; typical candidate windows are much shorter. The waveform is normalized for display and is not a calibrated loudness meter.
- FFmpeg calls are passed as argument arrays, with a finite timeout and clear failure messages. If FFmpeg or the source audio is unavailable, the editing and caption table remain usable without the chart.
- Phrase cuts are source-time EDL changes, so they do not rewrite media on disk. The existing export duration limits, minimum piece duration, and timeline overlap validation still govern final rendering.

## G. Remaining work

- Install project requirements and smoke-test the live Streamlit interface, including cache reruns, multiselect reset after edits, waveform chart rendering, Undo/Redo and persistence after restart.
- Add a graphical draggable waveform/caption timeline and word-level keyboard editing; this phase intentionally uses a table, multiselect and existing timeline controls instead of introducing a frontend component or dependency.
- Review a real exported edited clip with MP4, SRT, VTT and EDL together. Check word-edge cuts and story continuity manually, especially when adjacent captions are merged into phrase groups.
- A semantic speech segmenter or forced aligner could improve grouping for punctuation-poor transcripts; current grouping remains timestamp/punctuation heuristics and should be reviewed by the creator.
