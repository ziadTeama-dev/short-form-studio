# Release A implementation handoff

**Date:** 19 October 2026  
**Scope:** provenance-first editorial ranking and Creator Brief integration.  
**Status:** implemented and targeted-tested; full-suite execution and real-footage evaluation remain incomplete.

## 1. User-visible changes

- The Streamlit Creator Brief now includes content intent, viewer/subject, language preference, preferred duration, tone, include/avoid topics, an instruction, audience sophistication, creator style guidance, and a policy for profanity in *generated packaging*. The source transcript and source captions are not silently censored or rewritten.
- The CLI accepts `--audience-level`, `--creator-style-guide`, and `--profanity-policy`. Both entry points continue through the existing shared pipeline.
- Creator-brief values are normalized, sent into ranking/critique prompts, affect visual-proxy quota policy for reaction/gameplay/visual-action goals, and participate in the deterministic analysis cache key.
- The preliminary Gemini ranking pass is text-only because global source overview frames are not timestamp-aligned to a specific candidate. It cannot use those frames to score the look or action of a particular moment.
- After shortlisting, a bounded number of timestamped frames are sampled from candidate windows. Only decodable frames belonging to an actual shortlisted candidate and within its source interval are supplied to the final critic. The current configured total frame budget is capped at 12. Missing/corrupt evidence is described as unknown rather than guessed.
- When the transcript is empty or extremely sparse but scene-change candidates exist, the analyzer skips a text-only ranking request on placeholder text and creates a time-spread shortlist for candidate-aligned visual critique. Scene-change windows are explicitly treated as proxies, not verified actions, laughter, or emotion.
- Final clips must identify a real shortlisted `source_candidate_id`; their selected time interval must overlap the claimed source candidate by at least the configured minimum overlap. Invalid IDs and non-overlapping timestamps are dropped before refinement/export.
- Candidate-set selection now promotes source-time coverage before filling from strong dense regions. This is a diversity heuristic, not a measured increase in editorial quality.
- The UI calls the existing internal score **Editorial Potential**, explains that it is uncalibrated, reduces the primary score panel to a few interpretable dimensions, and labels the viewing-continuity curve as a hypothetical estimate. The internal `virality_score` field remains for compatibility.
- Added a dated comparison of official competitor pages and a hypothesis-labeled initial beachhead scorecard.

## 2. Files changed relative to the supplied audited ZIP

- `app.py` — additional Creator Brief controls, clearer candidate provenance/evidence copy, uncalibrated score labels, and creator brief/source-candidate data in the export manifest.
- `cli.py` — CLI flags for audience sophistication, style guidance, and generated-packaging profanity policy.
- `config.py` — bumped analysis-cache version so prior results are not reused across this provenance-aware prompt/schema behavior.
- `modules/gemini_analyzer.py` — text-first ranking, bounded candidate-evidence filtering, provenance validation, sparse-transcript visual-first shortlist, neutral visual placeholders before evidence, and diversity-aware final selection.
- `tests/test_creator_brief_and_discovery.py` — regression tests for script-neutral signals, visual-only discovery, Creator Brief normalization/cache separation, evidence timestamps and limits, source-candidate provenance, unknown/duplicate IDs, shortlist diversity, and visual-first time spread.
- `README.md` — clarified that Editorial Potential and viewing-continuity values are uncalibrated estimates and documented evidence constraints.
- `CHANGELOG.md` — Release A changes and limitations.
- `docs/COMPETITIVE_POSITIONING.md` — dated official-page comparison, project gaps and evaluation standard.
- `docs/BEACHHEAD_SCORECARD.md` — provisional customer-segment scorecard and creator discovery/pilot method.

## 3. Reused architecture

The implementation extends the existing Streamlit app, CLI, `modules/pipeline.py`, candidate engine, Pydantic analysis schemas, candidate frame sampler, FFmpeg video workflow, and existing quality-control path. It does not add a second pipeline, new framework, new detector dependency, direct publishing integration, or new default per-frame model calls. The internal score field is retained rather than forcing a cache/API migration.

## 4. Test evidence

### Final focused run — passed

Command:

```bash
python -m pytest -q -o addopts='' \
  tests/test_creator_brief_and_discovery.py \
  tests/test_candidate_frame_sampling.py \
  tests/test_analysis_cache.py \
  tests/test_gemini_prompt_format.py \
  tests/test_cli.py \
  tests/test_core.py \
  tests/test_pipeline.py \
  tests/test_post_render_qc.py
```

Result: **68 passed in 1.56 seconds; 0 failures; 0 skips reported.**

### Python syntax check — passed

```bash
python -m py_compile app.py cli.py config.py modules/gemini_analyzer.py \
  modules/candidate_engine.py modules/pipeline.py modules/video_processor.py \
  modules/quality_control.py
```

Result: exit status 0, no syntax errors reported.

### CLI surface — passed

```bash
python cli.py --help
```

Result: exit status 0. Help output included all three new Creator Brief options.

### Test collection — passed

```bash
python -m pytest --collect-only -q -o addopts=''
```

Result: **455 tests collected in 0.36 seconds.** Collection is not a test pass.

### Full suite — timed out; not passed

Command:

```bash
timeout 120s python -m pytest -q -o addopts=''
```

Result: **exit code 124 (120-second timeout)**. Pytest progress output reached approximately 47% of the suite before the timeout and did not produce a final test summary. The partial output showed progress dots and no visible assertion/error marker, but it cannot establish a complete-suite result. Do not describe the full suite as passing.

No live Gemini request, human-reviewed real-video benchmark, or real creator pilot was run in this environment.

## 5. Competitive positioning and beachhead

The comparison in `docs/COMPETITIVE_POSITIONING.md` is a desk-research snapshot dated 19 October 2026. It uses official product pages for OpusClip, Vizard, Klap, Descript, Submagic, Munch, Quso, and Riverside. Descriptions are vendor-advertised capabilities, not independent validation of accuracy, quality, or customer results. Prices and plan features can change. Munch's current homepage indicated it was no longer active as a direct service at the time checked, so it is not scored as a live direct competitor without re-verification.

The recommended first beachhead to test is **recurring podcast/interview creators**, because this segment most closely fits the current transcript/context/reframing/export workflow. It is a hypothesis, not verified market research. The scorecard assigns podcast/interview creators 29/35 and small production agencies 27/35, but every number is provisional product judgment rather than measured demand, paid conversion, or willingness-to-pay evidence. Agencies may have higher willingness to pay but current multi-tenant, team workflow, quota, billing, and hosted isolation capabilities are not production-ready.

The evidence-led differentiation to test is not generic “AI clipping” parity. It is whether source-linked candidate evidence, complete-story boundaries, lower duplication, explicit uncertainty, and technical checks reduce rejected suggestions and manual repair. No comparative superiority is established.

## 6. Known limitations / not implemented

- Full pytest suite did not complete within the 120-second execution cap; the slow test(s) must be isolated and run to a final summary.
- There is no human-labeled source-video benchmark in the deliverable. The repository benchmark still needs authorized/licensed samples and manual annotations.
- Scene-change candidates are proxies, not a semantic action, laughter, emotion, or audience-reaction detector. No broad claim of non-speech understanding is justified.
- Visual-first mode still needs Gemini for its final critique; it does not make local-only clip decisions.
- Candidate provenance validates IDs and interval overlap, but it does not prove the model's semantic narrative explanation is true. Human review remains necessary.
- Post-render QC, caption/layout checks, semantic completeness verification, real outcome CSV import, creator-feedback learning, automatic repair, and multi-tenant SaaS readiness are not completed by this Release A pass.
- API cost/runtime improvements have not been measured. Sparse/visual-first mode intentionally skips the preliminary text-ranking request, but cost savings have not been benchmarked.
- Price/feature comparisons with competitors are sourced from their official pages and are not a hands-on head-to-head test.

## 7. Next three engineering priorities

1. **Complete the suite reliably:** isolate the long-running test from the full-suite timeout, then rerun all 455 tests and record the final pass/fail/skip list.
2. **Establish editorial truth:** build a small consented, manually annotated set across interview, education/tutorial, gaming/reaction, and visual/action-led content (only where inputs are authorized). Measure candidate recall@K, human keep rate, context/punchline failures, boundaries, duplication, and language/genre slices.
3. **Validate the visual-first and rendered result end to end:** run authorized transcript-light/action-led and speech-heavy real clips through FFmpeg sampling, the Gemini final critic, reframing, subtitles, and final QC; record evidence gaps and human repair time before expanding non-speech detection or adding more score fields.

## 8. Proposed 3–5 creator pilot

Recruit 3–5 recurring podcast/interview creators or small producers with permission to process the chosen episodes. For each creator, compare one manually edited episode to one comparable episode using the tool. Log measured hands-on minutes, time-to-first-usable-export, candidates surfaced/kept/rejected, boundary/caption edits, context failures, successful renders, source/runtime/API calls, and known cost only where usage/pricing data is actually available. If clips are published, record the real platform metrics supplied by the creator at a consistent post age; keep unavailable metrics missing, not zero. Ask for a repeat order or paid pilot rather than interpreting verbal interest as revenue. Set success thresholds after the baseline has been observed.
