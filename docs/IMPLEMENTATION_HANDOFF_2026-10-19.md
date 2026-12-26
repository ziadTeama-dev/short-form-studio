# Implementation handoff — 2026-10-19

## Summary

This pass implements an incremental discovery, evidence, and quality-review upgrade on the existing shared Streamlit/CLI pipeline. It does not rebuild the application or claim SaaS readiness.

## What changed

- **Creator brief (P0-A):** Added optional content goal, audience/subject, preferred language, preferred duration, tone, include/avoid topics, and free-text instruction in Streamlit and CLI. The brief reaches Gemini ranking and critique. It is treated as selection guidance and cannot override source evidence or narrative completeness.
- **Cache separation (P0-A):** Analysis cache identity includes normalized creator brief, transcript text, title, source duration, platform/model, overview frame count, shot boundaries, candidate sampling limits, and relevant selection thresholds. The analyzer/code fingerprint changes when core implementation/schema inputs change.
- **Candidate-specific frame evidence (P0-B):** The analyzer extracts a capped number of frames for shortlisted candidates using one reused OpenCV decoder. Each frame is labeled with candidate ID and source timestamp in the final critique prompt. Missing frame evidence is explicitly unknown and extraction failure is fail-soft.
- **Language-neutral prefilter (P0-C):** Removed the English hook-phrase list. Local structural features are inspectable, and prefiltering preserves script/source diversity plus temporal coverage. Regression tests include Arabic, mixed script, and punctuation-poor text.
- **Non-speech discovery extension (P0-D):** Scene-change-proxy windows can preserve transcript-light visual moments. The code and prompts explicitly call this a proxy: it is not a laughter, emotion, cheering, or action detector.
- **Evidence-oriented editorial review (P0-E):** Final candidate schema and review UI now include hook type, opening evidence, setup/payoff evidence, and uncertainty notes. Story completeness remains a hard constraint in the prompt; AI scores remain estimates, not platform outcomes.
- **Post-render QC (P1-H):** Kept hard failure gates for unreadable media, invalid duration/dimensions, and missing required audio. Added bounded sampled black/blank/frozen-visual heuristics and FFmpeg silence/peak warnings as soft warnings only.
- **Delivery and analytics traceability (P1-I / P2 preparation):** ZIP exports include `manifest.json` and `manifest.csv`. The local analytics ledger now records clip ID, output filename, source boundaries, model/prompt/brief fingerprints, editorial fields, and QC signals.
- **Docs and regression coverage:** Updated README, CLI docs, environment example, changelog, technical audit, and tests.

## Files changed

- `app.py`
- `cli.py`
- `config.py`
- `modules/candidate_engine.py`
- `modules/gemini_analyzer.py`
- `modules/pipeline.py`
- `modules/quality_control.py`
- `modules/video_processor.py`
- `.env.example`
- `README.md`
- `CHANGELOG.md`
- `docs/CLI.md`
- `docs/TECHNICAL_AUDIT.md`
- `tests/test_cli.py`
- `tests/test_pipeline.py`
- `tests/test_creator_brief_and_discovery.py` (new)
- `tests/test_candidate_frame_sampling.py` (new)
- `tests/test_post_render_qc.py` (new)

## Test evidence

### Successful checks

- Syntax compilation: `python -m py_compile app.py cli.py config.py modules/*.py modules/captions/*.py modules/framing/*.py tests/test_creator_brief_and_discovery.py tests/test_candidate_frame_sampling.py tests/test_post_render_qc.py` — passed (exit 0).
- Focused changed-path/core regression set: `python -m pytest -o addopts='' -q tests/test_pipeline.py tests/test_creator_brief_and_discovery.py tests/test_candidate_frame_sampling.py tests/test_post_render_qc.py tests/test_analysis_cache.py tests/test_cli.py tests/test_core.py tests/test_gemini_prompt_format.py tests/test_transcript_fallback.py tests/test_youtube_url_validation.py tests/test_analytics.py` — **69 passed, 8 subtests passed in 5.82s**.
- Additional previously completed groups:
  - `python -m pytest -o addopts='' -q tests/test_core.py tests/test_cli.py tests/test_pipeline.py tests/test_analysis_cache.py tests/test_creator_brief_and_discovery.py tests/test_candidate_frame_sampling.py tests/test_post_render_qc.py tests/test_gemini_prompt_format.py tests/test_transcript_fallback.py tests/test_youtube_url_validation.py tests/test_analytics.py` — 64 passed, 8 subtests passed in 1.49s (before the two extra frame/script-bucket regressions were added).
  - `python -m pytest -o addopts='' -q tests/test_any_content_reframing.py tests/test_audio_cleanup.py tests/test_audio_engine.py tests/test_benchmarking.py` — 54 passed in 25.67s.
  - `python -m pytest -o addopts='' -q tests/test_active_speaker_switching.py tests/test_caption_e2e.py tests/test_caption_engine.py tests/test_context_aware_clip_reframe.py tests/test_embeddings.py tests/test_framing_decision.py` — 114 passed in 16.83s.
  - `python -m pytest -o addopts='' -q tests/test_framing_intelligence.py` — 58 passed in 0.14s.
  - `python -m pytest -o addopts='' -q tests/test_gemini_timeout.py tests/test_local_transcript.py tests/test_output_filenames.py tests/test_platforms.py tests/test_reframing_content_aware.py` — 16 passed in 0.83s.
  - `python -m pytest -o addopts='' -q tests/test_reframing_routing.py tests/test_speaker_centering.py tests/test_static_caption_and_selection_fixes.py` — 53 passed in 0.65s.
  - `python -m pytest -o addopts='' -q tests/test_subject_detection.py tests/test_subtitles.py tests/test_thumbnail.py tests/test_transcript_fallback.py tests/test_video_engine.py tests/test_youtube_retry.py tests/test_youtube_url_validation.py` — 60 passed, 8 subtests passed in 3.64s.
- Test collection: `python -m pytest -o addopts='' --collect-only -q` — **442 tests collected in 0.57s**.

Some test groups overlap, so the counts above must **not** be added to imply a total unique passed count.

### Timeouts / not verified

- `python -m pytest -q` — exceeded the 120-second execution limit before a final summary; no assertion-failure summary was emitted. This is **not** a full-suite pass.
- `python -m pytest -o addopts='' -q tests/test_framing_render.py` — exceeded 120 seconds after five progress dots, at an expensive real FFmpeg/synthetic 1080x1920-media fixture. No assertion failure was emitted before timeout.
- `python -m pytest -o addopts='' -q tests/test_gemini_timeout.py tests/test_letterbox_detection.py tests/test_local_transcript.py tests/test_output_filenames.py tests/test_per_shot_render_integration.py tests/test_platforms.py tests/test_reframing_content_aware.py` — exceeded 120 seconds after ten progress dots; no final summary.
- `python -m pytest -o addopts='' -q tests/test_subject_detection.py tests/test_subtitles.py tests/test_thumbnail.py tests/test_transcript_fallback.py tests/test_video_engine.py tests/test_video_processor.py tests/test_video_processor_v28.py tests/test_youtube_retry.py tests/test_youtube_url_validation.py` — exceeded 120 seconds after 47 progress dots; no final summary.

No live Gemini request, external YouTube download, or platform-performance evaluation was performed. No labeled real-video benchmark was available, so this pass makes no measured clip-quality or view-retention improvement claim.

## Known limitations

- Scene changes are only a proxy for possible moments; a detector for laughter/cheers/actions and robust audio-event discovery is not included.
- Candidate-specific frame evidence is bounded and does not run a semantic face/action verifier. Subject clipping in final renders and automated caption timing/overflow/safe-zone checks are incomplete.
- QC is advisory for black/frozen visual signals and silence/peaks. No warning is not proof of quality or story completeness.
- No CSV import of actual posted outcomes, outcome dashboard, or minimum-data personalization is implemented.
- Truthful packaging variants and a dedicated rendered-variant comparison workspace remain future work.
- The current product remains a local single-process Streamlit app. Multi-user hosted deployment requires authentication, tenant/job isolation, private object storage, job queue, quotas/rate limits, cleanup TTL, secrets controls, billing, and deletion/privacy controls.

## Three highest-value next tasks

1. **Run a fixed labeled pilot benchmark:** annotate relevant time spans and story completeness on a small authorized bilingual set; compare candidate recall, boundary error, duplicate rate, non-speech recall, and reviewer approval before claiming quality improvement.
2. **Validate final-render editorial QC:** add deterministic synthetic-media integration tests for captions/safe zones, frozen/black runs, audio silence/peaks, and reframing cut-offs; explicitly measure false warnings before making warnings blocking.
3. **Close the outcome feedback loop:** implement CSV import keyed by stable clip ID/output filename, preserve missing metrics as missing, then show sample counts and descriptive comparisons by platform, length, language, hook and topic before attempting personalized ranking.

## Pilot validation protocol (proposed, not results)

Recruit **3–5** Arabic-speaking creators, podcast/video producers, or small agencies with permission to process source footage. Ask each to submit a representative authorized long-form video and a short creator brief. Have the creator review every generated clip and log: (1) approval rate, (2) minutes spent editing versus their normal workflow, (3) time-to-first-export, (4) render cost per output minute and processing time, (5) post results they voluntarily supply (views, average watch time/percentage viewed, completion, likes, comments, shares, saves, follows/leads where available), and (6) repeat usage over the next few weeks. Record platform, duration, language, hook type, QC warnings, and sample count; compare like with like, report uncertainty for small samples, and do not treat views as the only success metric. These are proposed measurements only, not existing results.
