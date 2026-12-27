# Changelog

## 2026-12-27 — Multi-model Gemini failover and background-job resume
- Increased the default Gemini candidate-ranking client timeout to 900 seconds and configured explicit SDK retry options for transient 408/429/5xx responses.
- Synchronous candidate-ranking timeouts now retry the selected model first, then fail over to the next configured model after the bounded retry budget. The error path records that a timed-out synchronous generation may still complete server-side.
- Background POST creation keeps SDK-level automatic retries disabled to avoid transparent duplicate interactions; polling a known interaction ID retries transient network timeouts safely.
- Added regression tests for the actual `_call_json` timeout-to-fallback path, no-duplicate background creation on ambiguous timeout, background polling retry, and SDK HTTP option construction.
- Added ordered Gemini model routing with default fallbacks `gemini-helium` and `gemini-3.5-flash-lite`, plus an optional extra fallback list for models requiring a paid API tier.
- Added bounded retries with jitter and `Retry-After` support for confirmed service/model overload; only clearly model-specific request/token rate limits trigger 429 failover. Billing, spend-cap, daily-quota, authentication, and deterministic request errors remain visible.
- Routed candidate ranking, final critique, backup critique, and optional Agentic Video review through the same per-analysis model selection.
- Added atomic local state containing only the last successful model ID and resumable checkpoints for accepted background interaction IDs. Polling failures preserve the original job instead of submitting duplicate requests.
- Added regression coverage for overload failover, model-specific 429, daily quota protection, model-not-found skipping, timeout behavior, persisted model selection, background failover, and resume without duplicate job creation.
- Added a bounded local YouTube source cache (14-day TTL, 8 GB cap) so retries after exhausted model failover can reuse an already-downloaded, media-validated MP4 rather than downloading it again.


## 2026-12-27 — Speaker Intelligence (optional local diarization + visual association)
- Added optional local speaker diarization through pyannote Community-1, with a source-versioned cache containing anonymous timestamped speaker labels only. Audio is decoded to a temporary mono 16 kHz WAV, processed locally, then removed.
- Added conservative per-shot association between diarization turns and existing tracked faces using synchronized lower-face motion. High-confidence speaker scores now influence the existing HysteresisSelector and predictive camera without replacing composition or render validation.
- Threaded speaker turns through Streamlit, CLI, shared pipeline and FFmpeg rendering. Turns are remapped through non-destructive timeline montages when users make manual multi-segment edits.
- Added opt-in dependency instructions, Hugging Face token setup, CPU-first defaults, ambiguity handling, fail-soft fallback, and pure tests for turn normalization, overlap, face mapping, off-screen/ambiguous speakers, timeline mapping, and hysteresis.
- Limits: this is conservative mouth-motion correlation, not a learned active-speaker network. No real creator-video, Egyptian Arabic, or retention benchmark is claimed. Optional dependency/model access and live media tests are still required locally.

## 2026-10-22 — Phase 7 synchronized timeline playback preview
- Added an on-demand, low-resolution MP4 preview for the selected timeline ranges and output ordering, reusing the existing FFmpeg candidate-preview/montage path and the shared prepared-job workspace.
- Registered local preview files with Streamlit's media manager and passed the generated URL into the repository-local component; the video is not embedded as a base64 payload. A missing runtime or unavailable media manager degrades gracefully.
- Added source-time ↔ assembled-output-time mappings. Playback synchronizes the playhead across the retained-video, waveform, caption, and output-order lanes; clicking retained source intervals or output-time blocks seeks into the preview, and the live caption follows the mapped source timestamp.
- Added a signature over the current bounds/ranges/order so edits invalidate a mismatched preview. Fixed a missing `run_command` import on the candidate-preview path discovered by the real FFmpeg integration test.
- Added a synthetic FFmpeg integration test that checks the assembled proxy duration and confirms the original source remains byte-identical, plus mocked Streamlit media registration and real-JavaScript component harness coverage.
- Verification: all 556 collected pytest nodes passed across completed, smaller test groups. The largest combined test invocations can exceed the command timeout because tests create and render synthetic media, so this is not recorded as a single successful full-suite invocation. `compileall`, both timeline JavaScript syntax checks, and CLI `--help` passed. Streamlit/browser smoke testing remains unavailable in this environment because Streamlit is not installed; no creator video or live Gemini request was used.

## 2026-10-22 — Phase 6 interactive multi-track timeline
- Added a repository-local SVG/JavaScript Streamlit component showing retained/removed video ranges, relative RMS waveform bars, source-timed caption cues, and output sequence on aligned lanes. It introduces no new frontend or API dependency.
- Enabled drag-to-trim on segment edges, drag-to-shift within a valid neighboring gap, and drag-to-reorder in the output lane. Component edits are revision-tagged; Python checks bounds, minimum piece length, overlaps and staleness before committing through the existing timeline undo/redo stack.
- Integrated the component with the existing waveform cache and montage/EDL render path. Source media and source timestamps remain immutable, and export timing is still resolved by the canonical EDL.
- Added tests for component acceptance, stale updates, bounds/overlap rejection, output order, local asset wiring, JavaScript parsing, and a mocked-DOM drag/message smoke harness.
- Verification: the focused timeline, waveform, transcript edit, project store, pipeline and CLI group passed 70 tests; 546 non-`video_processor_v28` test cases passed across completed file groups, including 10 framing/render integration tests. The five `video_processor_v28` test cases produced passing results in partial/individual runs, but one-shot invocations of that module timed out after three/four progress dots, so the full suite is not claimed as a single-run pass. Node syntax and pure-JS trim/reorder assertions, `compileall`, and CLI `--help` passed. Streamlit is not installed here, so interactive browser/iframe behaviour needs local smoke testing. No actual creator video or live Gemini request was used.

## 2026-10-22 — Phase 5 transcript-driven editing and waveform review
- Added source-timestamped phrase grouping based only on transcript punctuation and timing, plus non-destructive phrase removal that subtracts selected intervals from the active timeline. The resulting cuts remove both picture and audio through the existing FFmpeg montage/EDL render path; removed transcript cues are omitted when captions are mapped to output time.
- Added `modules/waveform.py` to extract an 8-bin-per-second relative RMS preview from a bounded audio interval, with FFmpeg discovery, input validation, timeout handling, a duration cap, and no semantic claims. Streamlit caches waveform output by source modification time and range.
- Added a waveform/caption-track expander that labels cues as kept/removed and a transcript editing panel that separates text correction from actual media cuts. Timeline Undo and Reset restore previously removed source ranges; the project store persists the current ranges through its existing EDL state.
- Added tests for phrase grouping, retained-range filtering, interval subtraction, tiny-fragment guards, FFmpeg waveform extraction, and caption mapping through the final EDL.
- Verification: all 545 collected test cases showed passing assertions across completed test-file groups and individually filtered render tests, with 8 subtests also passing; the key Phase 5 regression group passed 65 tests in 2.97 seconds. `compileall` and CLI `--help` passed. A one-shot full-suite run did not finish inside the 180-second limit; the existing `test_framing_render.py` module printed all 10 tests as passed but its pytest process did not exit before the execution timeout. Streamlit is not installed here, so interactive widget behavior was not smoke-tested; no real creator video or live Gemini request was used.

## 2026-10-22 — Phase 4 non-destructive multi-segment timeline editor
- Added `modules/timeline_editor.py` with source-timestamped timeline intervals, split/trim/delete/reorder helpers, undo/redo-compatible edit state, duration and overlap guards, canonical EDL construction, and source↔output time mapping for non-chronological segment order.
- Added an FFmpeg montage assembly step for timeline-edited candidates. The shared render pipeline maps transcripts and shot boundaries into montage time, applies the existing caption/reframing/cleanup pipeline, composes post-render timing changes back to original source time, and emits canonical `.edl.json` plus correctly remapped SRT/VTT sidecars.
- Extended project-store schema to version 2 with a migration adding `candidates.edit_ranges_json`; internal edits persist and restore with saved projects. Original media remains immutable; montage files are temporary and cleaned after rendering.
- Added Streamlit controls to split, trim, remove, reorder and reset timeline pieces, undo/redo, view output ordering, preview the assembled edit, and warn when source chronology is changed. A multi-segment render must retain 8–90 seconds and each piece must be at least 0.25s.
- Verification: 60 focused tests passed in 2.78 seconds. The full suite collected 536 tests and reached 100% with exit code 0; compileall passed. FFmpeg created a real synthetic montage with audio, and a render-path integration test verified transcript mapping into montage time, composition back to source EDL, sidecar cue timing, and temporary-file cleanup. Streamlit UI smoke testing is not possible in this environment because Streamlit is not installed. Reordered edits are creator-directed and must be checked for narrative clarity; the system does not guarantee semantic continuity after manual reordering.

## 2026-10-22 — Phase 3 persistent projects and review state
- Added a local, versioned SQLite project store and durable per-project source copies under `.shortform_projects/`, while keeping temporary render/previews in the existing disposable job workspace.
- Saved candidate payloads, analysis options, transcripts, source identity, shot boundaries, Include/Reject choices, edited source boundaries, transcript corrections, project status, and references to rendered MP4/SRT/VTT/thumbnail/EDL artifacts.
- Added Streamlit project resume/open and confirmed deletion controls. Reopening reconstructs the saved `PreparedJob` without rerunning analysis; render failures attempt to restore a fresh temporary review workspace from the durable project source.
- Added path-containment checks, SQLite foreign keys/WAL, schema version metadata, source-copy staging, and local database/media ignore rules. API keys are not persisted.
- Verification: 6 project-store tests passed; a focused 75-test group passed; the broad non-render-heavy suite exited successfully across 39 files; compileall passed. Interactive Streamlit smoke testing was unavailable because Streamlit is not installed in this execution environment. No live Gemini, YouTube or real-media rendering claim is made.

## 2026-10-22 — Phase 1 sparse visual-motion fusion
- Added `modules/visual_events.py`, a CPU-first optional sparse optical-flow detector that streams FFmpeg-decoded 160×90 grayscale frames sampled at 1 FPS and emits source-timestamped `motion_spike` records with heuristic provenance.
- Fused motion evidence into candidate windows and candidate prompt metadata; visual-only windows can enter discovery without pretending that movement proves an action, reaction, or gameplay event.
- Added explicit cache-key participation, fail-soft pipeline integration, Streamlit opt-in, and the `--visual-motion-analysis` CLI flag. The extra video pass is disabled by default.
- Added unit and synthetic FFmpeg integration tests for motion thresholds, candidate discovery, prompt provenance, cache invalidation, pipeline control, and CLI wiring. No real creator-video or human-label quality improvement is claimed.

## 2026-10-22 — Phase 1 acoustic-signal candidate fusion
- Added an optional, CPU-first RMS/peak audio scan that streams decoded mono PCM in bounded windows, caches by source identity/size/duration, and emits timestamped `energy_spike`, `energy_drop`, and sustained `near_silence` records with detector provenance and uncalibrated heuristic strength.
- Fused overlapping signal events into existing candidate metadata and added a limited, temporally diverse `audio_event_proxy` discovery path for transcript-free acoustic transitions. Candidate prompts state that acoustic spikes are not proof of laughter, cheering, emotion, impacts, or any other semantic cause.
- Added Streamlit and CLI controls to disable the extra audio pass. Missing FFmpeg/audio and detector failures degrade to the existing candidate paths.
- Repaired content-type scoring weights for `clarity` and `conflict`: existing education/debate bias entries previously named dimensions missing from the base-weight map, so those adjustments were ignored.
- Added unit and pipeline regression tests plus synthetic FFmpeg media verification. Audio-event confidence is not calibrated against human labels, and no semantic audio-event model is included.

## 2026-10-22 — Phase 0 timeline, AUTO framing, and transcript-free processing
- Fixed shared-pipeline AUTO routing so the advanced per-shot framing planner receives `auto`; Gemini's composition recommendation is a hint, while explicit user overrides still take precedence.
- Made audio presence detection explicit and allowed video-only or transcript-sparse inputs to proceed through the existing visual-first discovery path. Silent-source output validation no longer requires an audio stream.
- Added a canonical non-destructive EDL representation with original-source and final-output time mapping; jump-cut retained ranges are recorded and SRT/VTT sidecars are remapped to exported time. Each rendered clip can include an `.edl.json` sidecar and export manifest metadata.
- Relaxed structured analysis contracts to permit zero accepted clips and explicit `KEEP`, `REVIEW`, `REJECT`, or `INSUFFICIENT_EVIDENCE` decisions, avoiding forced filler clips and returning actionable no-result reasons.
- Added regression coverage and `docs/PHASE_0_IMPLEMENTATION_AUDIT.md`. Semantic audio event models, full drag-and-drop editing, external-model validation, and long-form resumable jobs remain out of scope for this Phase 0 change.

## 2026-10-20 — Arabic segmentation, transcript corrections, and editorial evaluation
- Added Unicode-aware Arabic/mixed-script sentence segmentation for `؟`, `۔`, full-width punctuation, and quoted terminal marks, while protecting common abbreviations, initials, and decimal boundaries. Punctuation-poor ASR retains its 8.5-second safety flush.
- Changed similarity preprocessing to compute one vector per candidate in a single batch. Renamed the default hash embedding behavior honestly as lexical/character fingerprints; added a CPU-first, lazy optional multilingual SentenceTransformer provider that is local-cache-only unless model downloading is explicitly enabled.
- Added a candidate-local transcript/caption correction editor. It copies cue records, keeps source timestamps/order fixed, and uses the correction for the selected clip's burned-in captions and SRT/VTT sidecars only.
- Categorized post-render QC as strict media failures, unapplied repair suggestions, and heuristic human-review warnings. ZIP manifests retain the previous fields and now add categorized QC fields under manifest version 3.
- Added a private JSONL editorial benchmark schema/template and `evaluate_editorial.py` for top-K human keep rate, highlight recall/IoU/boundary error, story/context and duplicate labels, correction burden, framing/technical QC outcomes, usage metadata when known, and language/genre slices. No real-video results are claimed.
- Added focused regression tests for the above. The full suite and live Gemini/model integration remain subject to the final run recorded in the handoff.

## 2026-10-19 — Release A: provenance-first editorial ranking
- Keep the initial Gemini ranking request text-only: unrelated global overview frames are no longer presented as if they depict individual candidate moments. Candidate-specific, timestamped frames are attached only in the final critique, with missing/corrupt evidence described as unknown.
- Validate each final segment's source candidate ID and require its output interval to overlap the referenced shortlist candidate window; unverified mappings are dropped instead of entering review/export with misleading provenance.
- Reserve a small scene-change-proxy quota for reaction/gameplay/visual-action briefs while preserving the explicit limitation that scene cuts do not detect action, emotion, or laughter.
- Extend the creator brief with audience sophistication, brand/style guidance, and a profanity policy for generated packaging; thread these values through Streamlit, CLI, prompts, discovery policy, and deterministic cache identity. Original transcript words are not silently censored.
- Rename the visible score to Editorial Potential and identify the viewing-continuity curve as hypothetical and uncalibrated. Keep the internal `virality_score` property for compatibility.
- Add dated official-page competitive desk research and a hypothesis-labeled beachhead scorecard. No labeled real-video benchmark, live Gemini evaluation, or measured competitive superiority is claimed.

## 2026-10-18 — Privacy and reliability hardening
- Strictly validate and canonicalize supported YouTube URL forms.
- Add explicit Gemini data disclosure and consent gate in Streamlit.
- Explicitly request `store=False` for Gemini interactions and document unresolved background-mode retention semantics.
- Make candidate previews opt-in and cache preview paths across Streamlit reruns.
- Generate ZIP exports on demand using a disk-backed archive.
- Add YouTube URL regression tests and GitHub Actions test workflow.
- Verified official model catalog: retained `gemini-3.8-flash` as default and stopped advertising deprecated `gemini-3.7-flash` as a UI preset.

## 2026-10-19 — Creator-guided discovery and candidate evidence
- Added an optional creator brief to Streamlit and CLI, threaded into Gemini ranking/critique and a deterministic analysis cache identity.
- Removed English-only hook vocabulary from local prefilter signals. Exposed language-neutral structural hints and added round-robin script/source plus temporal coverage before Gemini ranking.
- Added a bounded scene-change-proxy discovery path for visual/transcript-light windows. Its prompt labeling explicitly avoids claiming laughter or emotion detection.
- Added candidate-specific, source-timestamped frames for shortlisted candidates, with a hard cap of 12 images by default and fail-soft extraction.
- Added structured opening/setup/payoff evidence and uncertainty notes to candidate review, post-render black/frozen-frame and audio-silence/near-clipping advisory warnings, and JSON/CSV manifests in ZIP exports.
- Expanded analytics ledger fields with output clip IDs, source timestamps, model/prompt/brief fingerprints, editorial signals, and QC warnings.
- Added regression tests for Arabic/mixed scripts, non-speech scene-proxy discovery, brief/cache isolation, candidate frame labeling/budget, and advisory QC heuristics.
- Full `pytest -q` exceeded the command timeout before producing a final summary; targeted core/CLI/pipeline/cache/QC tests passed. No live Gemini or real-platform performance integration was run.

## 2026-10-22 — Phase 2 story integrity and reversible boundary repair
- Added `modules/story_integrity.py` to validate transcript timestamps, conservatively repair boundaries that cut through cues, inspect continuation markers, and report `KEEP` / `REVIEW` / `REJECT` outcomes without pretending heuristics prove narrative completeness.
- Kept the Gemini completeness flag/score as a hard gate; explicit missing setup/payoff evidence is rejected, incomplete/unverified evidence is reviewed, and uncertain endings are flagged rather than expanded into unrelated speech.
- Persisted original AI boundaries, repair actions, and integrity flags on segments; exposed them in Streamlit review, added a restore-original-boundaries action, and included audit fields in JSON/CSV exports and the optional analytics ledger.
- Added Phase 2 regression tests for cue splitting, bounded expansion, continuation, missing evidence, explicit missing payoff, duration caps, reversible repair provenance, and compatibility with old cached segment payloads.
- Verification: 523 collected tests passed across separated groups (including the five v28 pacing/loudness render cases when run in smaller selections). A single full-suite run exceeded 300 seconds at ~55%, and running the entire v28 file at once timed out despite each test passing separately; there is no successful one-shot full-suite summary. No real-media human evaluation or live Gemini request was run.

## Gemini final-critique 503 resilience (2026-10-22)

- Added bounded exponential-backoff retries for explicit transient HTTP 429/500/502/503/504 responses while creating the Gemini background critique job.
- Added bounded retries for transient failures while polling an existing interaction ID; polling retries never recreate the job.
- Background job creation intentionally does not retry ambiguous connection timeouts, to avoid accidentally starting duplicate jobs when the server may already have accepted a request.
- Deterministic errors such as HTTP 400 are not retried. Repeated overload now returns an actionable error including the HTTP status and retry-later guidance.
- Added `GEMINI_BACKGROUND_START_RETRIES` and `GEMINI_BACKGROUND_POLL_RETRIES` (default 2 each). Set either to 0 to disable that retry class.
- Added regression tests for recovery after two 503s, exhaustion messaging, no retry on 400, and polling retry without recreating a job.
