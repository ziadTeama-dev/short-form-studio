# Changelog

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
