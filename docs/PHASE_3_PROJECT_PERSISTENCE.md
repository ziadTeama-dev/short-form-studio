# Phase 3 — Persistent projects and review workspace

Date: 2026-10-22

## Architecture changes

- Added `modules/project_store.py`, a small SQLite-backed local project store with versioned schema metadata, SQLite foreign keys, WAL mode, per-operation connections, and a 5-second busy timeout.
- Added `PROJECTS_DIR` at `.shortform_projects/`, ignored by Git. The database persists editing metadata; each project receives a private stable source-media copy under `.shortform_projects/media/<project-id>/source/source.mp4`.
- Kept disposable per-run artifacts in the existing `temp/jobs/` workspaces. When a saved project is reopened, the app creates a fresh temporary workspace for previews while reading the original media from the durable project folder. `render_prepared()` can therefore continue deleting temporary workspaces without destroying the saved source.
- Added the optional `project_id` to `PreparedJob` as a trailing default field, preserving existing positional/keyword construction compatibility.

## Files changed

- `modules/project_store.py` — project, candidate decision, and output-artifact tables; schema initialization; safe source copying and path validation; candidate-state persistence; project status/history; project deletion.
- `config.py` — local projects directory constant.
- `modules/pipeline.py` — backward-compatible `PreparedJob.project_id` field.
- `app.py` — saves a project after analysis, persists edits and inclusion/rejection choices on Streamlit reruns, opens/resumes saved projects, restores transcript corrections and time boundaries, records rendered artifact paths, restores a fresh draft after a render failure, and provides a confirmed delete operation.
- `.gitignore` — excludes the local project database/media and SQLite WAL/SHM files.
- `tests/test_project_store.py` — round-trip, status/artifact, path containment, invalid ID/boundary, real Pydantic segment, and delete behavior tests.
- `README.md`, `CHANGELOG.md` — feature and limitation documentation.

## Implemented behavior

- Every successful new analysis attempts to persist a durable project and its candidates. If persistence fails (for example, due to disk space/permissions), the current session remains usable and the UI explicitly warns that restart/resume is unavailable for that draft.
- Candidate include/exclude choices, edited start/end times, and per-candidate transcript corrections are stored as the user interacts. The original candidate payload—including AI boundary provenance and story-integrity evidence—remains separate from the edited values.
- A saved project can be reopened in the sidebar without re-downloading the YouTube video or rerunning Gemini analysis. The source must still exist in its project folder.
- Project metadata stores no Gemini API key. Rendering uses the saved `PipelineOptions`; the API key is not needed just to resume candidate review.
- Successful render files are registered as project artifacts. The MP4, SRT, VTT, thumbnail, and EDL paths are recorded only when the file currently exists.
- “Save & close project” removes only the disposable job workspace. “Delete saved project” requires an explicit checkbox and deletes its metadata and private source copy; already-rendered files under `output/` are deliberately not deleted.
- On render failure, the disposable workspace may already have been cleaned by the existing pipeline. The app reloads a fresh temporary review draft from the persisted source and saved edit state when possible.

## Tests and verification

- `pytest -q -o addopts='' tests/test_project_store.py` — **6 passed**. The real-model round-trip test restores a `PreparedJob`, verifies edited boundaries and transcript correction, removes its disposable workspace, then verifies the durable source survives.
- Focused regression group across project storage, core, pipeline, CLI, cache, story integrity, editorial decisions and transcript edits — **75 passed in 2.63 seconds**.
- Broad non-render-heavy suite across 39 test files — **365 passed, 8 subtests passed in 31.82 seconds**.
- `python -m compileall -q app.py cli.py config.py modules tests` — passed.
- A Streamlit `AppTest` smoke run could not be performed in this execution environment because the `streamlit` package is not installed (`ModuleNotFoundError`). The app code compiled, but interactive runtime behavior still needs a local Streamlit smoke test after installing `requirements.txt`.
- No live YouTube download, live Gemini request, or real-media render was performed as part of this phase.

## Known limitations

- Persistent projects duplicate the normalized source video, so they require additional disk space. Projects are local to this working copy and are not synced to another computer.
- Analysis artifacts such as sampled frames and cached multimodal outputs are not all checkpointed as first-class resumable jobs. Reopening a project restores its reviewed candidates, transcript, source, options, and edits; it does not resume an interrupted analysis stage.
- Export files remain in `output/`. The database records their paths, not duplicate copies, so manually deleting or moving an export makes that artifact unavailable even though its metadata remains.
- This adds durable project snapshots and candidate review state, not a full multi-track timeline, arbitrary undo/redo stack, concurrent-job scheduler, or cloud/multi-user isolation.
- The UI has only been syntax-checked in this environment. Install dependencies and smoke-test the project selector, resume flow, render retry, and deletion flow in a real Streamlit session before delivery.
