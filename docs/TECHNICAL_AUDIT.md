# Technical audit (2026-10-18)

## Verified findings

- `modules/youtube_handler.py` previously extracted IDs by searching arbitrary strings for YouTube-looking substrings. It now accepts only HTTP(S), an explicit YouTube hostname allowlist, supported watch/shorts/embed/live/youtu.be paths, a single 11-character video ID, and canonicalizes accepted links to a watch URL. Credentials, nonstandard ports, malformed/ambiguous IDs, and lookalike hosts are rejected.
- The Streamlit UI now presents a clear disclosure and requires affirmative consent before analysis. The disclosure identifies transcript text and sampled frames sent to Google Gemini. This is UI consent, not a technical guarantee that the user has rights to the media.
- Gemini Interactions calls set `store=False` explicitly. Background interaction retention/retrieval semantics are not treated as verified: official Gemini documentation has presented conflicting guidance for `store=False` with background interactions. Test against the exact SDK/API version and project before relying on background mode for production privacy requirements.
- Candidate preview generation is now opt-in and generated preview paths are reused across reruns when they still exist.
- ZIP archives are generated only after an explicit click and written to a disk-backed temporary export file instead of building a `BytesIO` archive on every rerun.
- A GitHub Actions workflow installs development requirements and runs pytest on Python 3.11.
- The 2026-10-19 pass adds an optional creator brief across Streamlit, CLI, prompt construction, and cache identity. Transcript contents, title, source duration, model/platform, sampled overview-frame count, shot boundaries, brief, and relevant sampling thresholds contribute to cache separation.
- Candidate prefilter hints no longer use an English hook phrase list. Candidate prompts show inspectable structural hints and source type, and prefiltering preserves script/source and temporal diversity when reducing a large pool.
- A bounded scene-change-proxy window source can add transcript-light candidates. Its label explicitly says visual meaning is unverified; it is not presented as laughter/emotion/action recognition.
- A bounded candidate-specific frame sampler reuses one OpenCV decoder, extracts up to a configurable-but-capped 12 frames by default, and associates each image with a candidate ID and source timestamp in the final critique. Failures are fail-soft; missing visual evidence is marked unknown.
- Rendered media continues to fail hard on invalid duration, dimensions, unreadability, or missing required audio. Additional sampled black/frozen-frame and FFmpeg silence/peak checks are advisory warnings only. Heuristics can produce false positives and do not prove story completeness or caption correctness.
- ZIP exports now include `manifest.json` and `manifest.csv`; the analytics ledger records clip IDs, source boundaries, model/prompt/brief fingerprints, selected metadata, and QC warnings for later interpretation.

## Risks / not verified

- No live Gemini request was made; API key, account access, model availability, background status behavior, and provider retention were not integration-tested.
- The UI's model field accepts an arbitrary configured ID. Model availability changes by API/project; this audit does not claim every ID is currently available.
- ZIP download handling depends on Streamlit's download implementation and may still buffer content when serving the download. For very large exports, use authenticated file-serving infrastructure with streaming semantics.
- Temp/export TTL cleanup and concurrent active-job ownership need deployment-level review before running a multi-user hosted service. Do not expose this single-process Streamlit app as a multi-tenant service without access isolation and resource limits.
- Quality diagnostics are heuristic and do not establish semantic story completeness or Arabic/RTL correctness across all fonts/platforms. Use the benchmark protocol and manually review representative exports.
- The creator brief influences prompts and ranking; it is not a deterministic topic filter. The scene-change path is a proxy only. Visual-only discoveries may still be rejected if a complete self-contained moment cannot be supported.
- No post-performance CSV import/dashboard or minimum-data personalized ranking is included in this pass. Actual posted outcomes have not yet been compared with model estimates.
- Hook-overlay/boundary variants, automated caption safe-zone/overflow validation, subject-clipping detection in the rendered output, and a full final-render comparison workspace remain incomplete.
- The full suite can be slow due to media/FFmpeg tests. Only test results recorded in the final handoff are claimed.

## Gemini model IDs checked against official documentation

Checked 2026-10-18 against Google's [model catalog](https://ai.google.dev/gemini-api/docs/models) and model-specific pages. `gemini-3.8-flash` is listed as stable and is the configured default. `gemini-3.6-flash` is also listed as stable. `gemini-3.7-flash` is deprecated and automatically routed to 3.8 Flash, so the UI no longer advertises it as a preset; the model field remains editable because availability depends on the project and can change. References: [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash), [Gemini 3.6 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash), [Gemini 3.7 deprecation](https://ai.google.dev/gemini-api/docs/models/gemini-3.7-flash).

## Test handoff (2026-10-19)

A focused changed-path/core set passed **69 tests and 8 subtests in 5.82s**; see `docs/IMPLEMENTATION_HANDOFF_2026-10-19.md` for exact commands and other grouped results. `pytest --collect-only` collected 442 tests. The full suite and several real-media integration groups exceeded 120-second execution limits without emitting final summaries; these are recorded as timeouts, not passes or assertion failures. No labeled real-video benchmark or live Gemini integration was run.

## Follow-up implementation verification (2026-10-20)

The 19 October timeout note above records the result available at that time. The subsequent reliability/review update is documented in `docs/IMPLEMENTATION_HANDOFF_2026-10-20.md`. Its final release-candidate run completed with **483 passed, 8 subtests passed in 118.64 seconds**; a direct synthetic caption/per-shot render group also passed 3 tests. This remains offline test evidence, not a live Gemini or labeled real-video quality evaluation. Streamlit was not installed in the test environment, so the browser workflow was not smoke-tested.
