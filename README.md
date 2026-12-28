
## Automatic Gemini model failover

- Gemini requests now use a per-analysis model router. The primary model remains `GEMINI_MODEL`; by default, confirmed overloads fall back in order to `gemini-helium` and `gemini-3.5-flash-lite`.
- Configure the ordered fallback list using `GEMINI_FALLBACK_MODELS`. Paid-tier-only models such as Gemini 4 Neon/Carbon can be added explicitly using `GEMINI_EXTRA_FALLBACK_MODELS`.
- HTTP 500/502/503/504 and clear model-specific rate limits trigger bounded retries and fallback. Daily quota, billing, spend-cap, authentication, and malformed-request failures are not concealed by switching models. HTTP 408 is treated as transient. Synchronous client-side timeouts retry the same model first, then may switch to a fallback; a timed-out sync generation might still finish server-side. Explicit model-tier restrictions skip only that model; generic API-key or project-permission errors remain visible.
- Ranking, final critique, backup critique, and optional Agentic Video review share the same active model choice within one analysis. The most recently successful model is saved as a local model ID only.
- Successful analysis stages retain their existing local checkpoints. Background Interactions store their accepted interaction ID and model ID so polling can resume the same job; the app does not start a duplicate model job while an accepted interaction may still be running.
- See `docs/GEMINI_503_TROUBLESHOOTING.md` for configuration, failure handling, and API-access limitations.
- Ranking uses a 900-second client timeout by default (`GEMINI_RANK_TIMEOUT`) and bounded SDK retries for synchronous requests (`GEMINI_HTTP_RETRY_ATTEMPTS`). Background job-creation requests are not transparently retried on ambiguous network timeouts, preventing duplicate job submissions.
- Successfully downloaded YouTube MP4s are reused from a local cache for up to 14 days (8 GB maximum), so a later retry after all Gemini models are temporarily unavailable does not need to download the same source again. User-uploaded media stays outside this YouTube URL cache.

### AI request timeouts
Gemini calls are bounded by `GEMINI_TIMEOUT` seconds (default 120s). Final critique retries are bounded: transient HTTP 429/5xx errors retry twice with exponential backoff by default; connection timeouts are not retried during background-job creation to avoid launching duplicate jobs. The SDK uses the stable Gemini API v1 by default.

## v23 Video Engine

This version uses editorial per-shot reframing, stronger false-positive rejection, stable subject composition, and motion-aware crop easing.

# 🎬 YouTube → Short-Form Clip Studio

A Streamlit app and Python CLI that turn YouTube videos or local uploads into short vertical clips using transcript analysis, sampled video frames, Gemini structured analysis, shot-aware reframing, optional burned-in captions, platform-aware safe zones, and an **FFmpeg-native rendering pipeline**.

## Phase 1 — Agentic video understanding and reliable multi-clip selection

- The requested **Max clips** value now flows from Streamlit/CLI through the shared pipeline into Gemini analysis and the analysis cache identity. Final critique is asked to return up to that number when enough independent candidates genuinely pass the same editorial and story gates.
- When the first critique returns fewer usable clips than requested, a bounded recovery critique checks unused shortlisted candidates. It cannot re-use retained candidate IDs or overlapping time ranges, and it does not relax story-completeness, provenance, or duplicate checks.
- Analysis logs include candidate counts at prefiltering, ranking, shortlisting, final validation, recovery, normalization, and completion. Normalization now records rejection counts so a one-clip outcome can be traced to a specific gate instead of guessed.
- **Agentic Video is optional and off by default.** In Streamlit it requires a separate explicit checkbox for uploading the complete source video, including audio, to Google Gemini. The CLI equivalent is the explicit `--agentic-video` flag. Use it only for media you are authorized to share.
- Agentic mode uses a separate `v1beta` Gemini client and skips sources shorter than `GEMINI_AGENTIC_MIN_VIDEO_SECONDS` (default 300 seconds). For eligible long-form sources it temporarily uploads through Files API, waits for `ACTIVE`, adds timestamp-grounded audio/visual observations and valid missed moments to the existing candidate pipeline, then attempts to delete the uploaded file. API/model/account failures are logged and fall back to the existing transcript + candidate-frame pipeline. File-deletion failures are logged and may require manual cleanup in the provider console.
- Set `GEMINI_AGENTIC_*` in `.env` to customize upload polling, request timeout, and the number of additional moments. `GEMINI_AGENTIC_VIDEO_ENABLED=true` only sets the UI checkbox default; it does **not** bypass the separate user consent checkbox. The SDK dependency is `google-genai>=2.34.0`.
- Agentic Video requires a model/account/API combination that currently supports the feature. Google reported a service-side regression in October 2026 and later announced a fix; the static fallback remains necessary because provider availability can change. These additions are not a claim of measured retention or editorial-quality improvement; validate with rights-cleared test videos and the benchmark workflow.

## Phase 2 extension — Speaker Intelligence (2026-12)

- Speaker Intelligence is opt-in and runs locally at render time. It uses pyannote Community-1 to create anonymous source-local speaker turns, then correlates those turns with the existing per-shot face tracks using repeated lower-face motion.
- A trustworthy speaker-to-face association gives that track a bounded score bonus in the existing HysteresisSelector. The existing predictive camera, shot resets, framing validation, and FFmpeg renderer remain the rendering path.
- Speaker diarization runs once per source and is cached by source identity/version. For manual multi-segment timeline edits, source-time speaker turns are remapped into montage time before clip rendering.
- If the optional package, gated model access, token, audio stream, or inference is unavailable, the job continues with the existing visual framing. The feature is disabled by default and never sends source audio to a diarization cloud API.
- This first implementation uses conservative mouth-motion correlation; it is **not** a learned active-speaker model. It deliberately leaves off-screen and ambiguous speakers unmapped. Validate on licensed multi-speaker material, especially Egyptian Arabic, before relying on it.
- Setup and constraints: see `docs/PHASE_2_SPEAKER_INTELLIGENCE.md`. Install `requirements-speaker-intelligence.txt`, accept the [Community-1 model conditions](https://huggingface.co/pyannote/speaker-diarization-community-1), and set `HF_TOKEN` in your local `.env`. Streamlit toggle: **Audio & extras → Local Speaker Intelligence**. CLI: `--speaker-intelligence`. CPU is the default; CUDA is opt-in.

## Reliability repair notes (2026-10)

- Streamlit and CLI now call the same `modules.pipeline` core. The Streamlit flow exposes AI-ranked candidate previews and lets users include/exclude clips and edit start/end times before rendering.
- AUTO framing is rendered per shot. Each planned shot can use its own crop or padding filters; shots are concatenated at hard cuts before the continuous audio and caption/post-filter stages.
- The default similarity fallback uses normalized Unicode-aware lexical/character features and deterministic hashed vectors; it is **not** a semantic embedding model. An optional multilingual SentenceTransformer adapter is lazy, CPU-first, and restricted to locally cached model files unless downloading is explicitly enabled. The default dependency is `opencv-contrib-python` (do **not** install `opencv-python` alongside it); a tested core-OpenCV saliency fallback is retained for environments where the contrib saliency factory is unavailable.
- Every render job gets unique output names. Uploads are limited by `MAX_UPLOAD_SIZE_MB` (default `512` MB); Streamlit's upload limit is set in `.streamlit/config.toml` and should be kept in sync if you change that environment variable.
- **Editorial Potential scores and viewing-continuity curves are uncalibrated AI estimates**, not probabilities or measured view/retention forecasts. Use the benchmark workflow below with externally supplied videos and ground-truth annotations to measure specific behavior; this repository does not claim general reliability across all content categories.
- The optional **creator brief** supports content goal, audience/subject and sophistication, language preference, duration range, tone, topics to include/avoid, a style guide, profanity policy for generated packaging, and a free-text instruction. The UI and CLI feed these fields into local discovery policy, ranking/critique, packaging, and cache identity. These are preferences, not permission to invent dialogue or sacrifice a complete story.
- Ranking prefilter hints are language-neutral (question/exclamation punctuation, numbers, lexical diversity and density) rather than English hook-word lists. The first ranking request is text-only; candidate-specific, timestamped frames are attached in the final critic only after shortlisting. Visual/reaction-led briefs reserve a bounded quota for scene-change proxies; a cut is **not** a laughter/emotion/action detector.
- Candidate segmentation recognizes Arabic question/full-stop punctuation, full-width terminal marks, and mixed-language sentences; it avoids common abbreviations, initials, and a split decimal while retaining the 8.5-second fallback for punctuation-poor ASR. Candidate-pool similarity vectors are batched once per generation call. Duplicate filtering requires both source-time overlap and close content matches; topic-level cosine similarity alone is insufficient.
- Final critique receives a bounded set of verified, decodable frames associated with specific candidate IDs and source timestamps. Missing/corrupt/foreign visual evidence is labeled as unknown, and final source IDs/timestamps must map back to a shortlisted candidate window. Post-render QC separates strict media-validation failures from heuristic human-review warnings. Candidate-specific transcript corrections are saved as separate overrides, preserve cue times/order, and flow to burned-in captions and SRT/VTT sidecars without rewriting the source transcript.
- “Download All ZIP” packages successful MP4s and available SRT/VTT/cover files plus `manifest.json` and `manifest.csv` with source timestamps, packaging metadata, editorial evidence, and categorized QC fields (`manifest_version: 3`). These are local exports: the app does **not** directly publish or schedule posts to TikTok, Instagram, or YouTube.
- The local analytics ledger now stores richer selection context and stable output clip IDs to support later comparison with creator-supplied platform results. CSV **import of actual platform performance is not implemented yet**, so logged AI estimates must not be confused with measured outcomes.
- A new private JSONL benchmark under `benchmarks/editorial/` measures highlight recall@K, temporal IoU/boundary errors, human keep rate, story/context failures, duplication, caption correction burden, framing/QC failures, and known-only usage/cost, with language/genre slices and metric denominators. It contains templates only, not source media or real labeled results.

## Phase 2 — Story integrity and reversible boundary repair (2026-10)

- The final-critique pipeline now records deterministic transcript-boundary checks separately from Gemini's semantic completeness estimate. Small source-supported cue cuts can be repaired; uncertain context/payoff cases are flagged for review rather than treated as proven complete.
- Original AI timestamps, applied repairs, and integrity issues are retained with the segment and exported in the JSON/CSV manifests. Candidate review shows the details and offers **Restore original AI boundaries**.
- Explicitly reported missing setup/payoff evidence fails the quality gate. Visual-only sources are not rejected just for lacking speech, but story completeness remains a human-review responsibility when the available evidence cannot support it.
- See `docs/PHASE_2_STORY_INTEGRITY.md` for files, tests, and incomplete checks. Full-suite/rending limitations are reported honestly; this is not a claim of measured improvement on published clips.

## v30 — Per-shot framing, prediction, identity and repair

Extends v29's decision layer rather than replacing it. **The non-crop
capability is unchanged and remains the core feature:** AUTO can still decide
that cropping is the wrong answer, and now decides that *per shot*.

### New modules

| Module | What it does |
|---|---|
| `framing/shots.py` | Per-shot planning + hard-cut transition handling |
| `framing/camera.py` | Predictive camera: horizon, dead zone, accel/decel limits |
| `framing/relationships.py` | Evidence-based grouping + hysteresis subject selection |
| `framing/optimizer.py` | Bounded repair loop driven by structured violations |

### What changed

- **Per-shot decisions.** Reuses the existing FFmpeg-native
  `modules.shot_detector` (no second scene-detection system). Detection runs
  **once** over the sampled frames and is then bucketed by shot, so N shots
  cost one extraction pass, not N. Each shot gets its own targets, decision,
  candidates, repair loop, camera path and confidence.
- **Predictive camera.** Aims at the extrapolated subject position instead of
  the current one. The horizon scales with track trust, and an UNCERTAIN or
  LOST track is not led at all — leading a track you don't trust moves the
  camera somewhere the subject never goes. Dead zone, acceleration limit and
  approach deceleration prevent this from becoming twitchy.
- **Identity lifecycle.** `NEW → CONFIRMED → UNCERTAIN → LOST → REACQUIRED`.
  A single missed detection now marks UNCERTAIN (coasting on velocity) rather
  than destroying the track. `HysteresisSelector` requires a challenger to
  beat the incumbent *by a margin* **and** sustain it for consecutive frames,
  so one noisy frame can't steal the camera.
- **Relationship grouping.** Replaces pure proximity with five signals
  (proximity, relative scale, co-occurrence, motion similarity, eyeline).
  Proximity **gates** the score rather than merely contributing to it — see
  the bug note below for why that distinction mattered.
- **Repair loop.** Violations map to targeted repairs (re-centre on the
  clipped subject, lower the zoom ceiling, frame onto the endangered preserve
  region, or stop cropping). Bounded at 3 iterations; returns the best
  candidate across *all* rounds, so a repair must actually score better.
- **Content-aware padding.** Blurred background for photographic content;
  flat dark bars when screen/UI dominates, because blurring a slide or HUD
  smears its text into a distracting field.

### Two real bugs the tests caught

1. **Grouping ignored distance in practice.** Two faces at opposite frame
   edges scored **0.59** (threshold 0.52) and grouped, because proximity was
   one weighted term among five and the other four (identical size, eyeline,
   persistence, both static) all read as perfect agreement. Fixed by making
   proximity a multiplicative gate.
2. **The cut-hold keyframe landed after the cut.** The outgoing shot's path
   already ended exactly at the boundary, leaving no room, so the hold slid to
   `cut + 0.001` — reintroducing the cross-cut ramp it existed to prevent.
   Fixed by trimming the previous shot's keyframes past the boundary first.

### Performance (20s, 3-shot, 1280×720)

| Stage | v29 | v30 |
|---|---|---|
| Analysis only | 2.05s | **2.57s** (+0.5s for per-shot planning) |
| Full AUTO render | 23.84s | **15.1s** |

The render drop is **not** an optimization I made — it reflects this clip
resolving to the padding path, which is cheaper than evaluating a per-frame
camera expression. Analysis overhead (+25%) is the honest cost of per-shot
planning; it is sub-linear in shot count because detection is shared.

### Known limitations

- AUTO now renders each planned shot through its own crop-or-padding branch and concatenates shots at hard cuts. If framing analysis fails or produces no usable per-shot plan, the renderer falls back to its existing compatibility path. The synthetic pixel-level integration test verifies mixed pad/crop behavior, but external editorial review is still needed for real footage.
- Relationship grouping uses geometry and motion, not reliable speaker identity or semantic understanding of what matters in a scene.
- Prediction is linear extrapolation. It helps with steady movement and does nothing for abrupt direction changes.
- The repair loop optimizes a representative framing per shot, not every frame of the full camera path; path-level violations are not all repaired.

## v29 — Framing decision layer (AUTO mode)

The engine was structurally optimized around one question: *"where is the
best 9:16 crop?"* Cropping itself was never in question. This release adds
the stage that asks **whether** to reframe before asking **where**.

### The structural problem this fixes

`_crop_rect_normalized` computes `crop_h = 1/scale`, `crop_w = crop_h ×
(9/16) × (frame_h/frame_w)`, with `REFRAME_MIN_SCALE = 1.00`. So the *widest
possible* crop of a 16:9 source keeps **31.6% of its width** — and every
render path in the module cropped. Content spread wider than that had no
representable output, so the engine silently discarded whatever didn't fit.

Measured on a 1280×720 source with two subjects near opposite edges:

| Render path | Left subject | Right subject |
|---|---|---|
| Previous centre-crop | **0 px (destroyed)** | **0 px (destroyed)** |
| New padding path | 13,921 px | 13,690 px |

Both subjects were being lost entirely. This is the case earlier releases
documented as a hard geometric limit — it was, *given that cropping was the
only option*. Adding a non-crop output removes the limit.

### What was added

- **`modules/framing/` package** — a pure decision layer (no OpenCV, no
  ffmpeg, no I/O), so framing logic is testable without rendering video:
  - `targets.py` — `TrackedTarget` + `TargetTracker`: persistent IDs via
    IoU/distance/size affinity against each track's *predicted* position,
    with tentative/confirmed/lost states and coasting through brief misses.
    Replaces "nearest same-category target in the previous frame" with
    hardcoded `persistence = 0.75`, which swapped identities whenever two
    people crossed and carried no real persistence information.
  - `decision.py` — `crop_necessity()` scoring, `FramingAction`,
    `FramingDecision`, and group framing via minimum enclosing region.
  - `candidates.py` — strategically distinct candidates (tight / balanced /
    wide / group-fitted / hold-previous / **pad**), scored and compared, so
    "don't crop" can genuinely win. The old search only perturbed one idea
    over a ±0.06 grid.
  - `validation.py` — structured failure detection (face clipped, subject
    lost, preserve-region cropped, excessive zoom, camera jump, nervous
    jitter) with severities, instead of accepting whatever `optimize_crop`
    returned.
  - `composition.py` — headroom / lead room / thirds / subject scale /
    caption safety as **soft** preferences that can never veto keeping a
    subject in frame.
- **`_video_filter_padded()`** — fit-and-pad rendering with a blurred
  zoom-filled background. This is what makes a non-crop decision renderable.
- **`plan_framing()`** — runs the layer over sampled frames, reusing the
  existing extraction and `perceive()` detectors at a lower sample count.

### Scope and honesty about it

- **AUTO only.** Explicit modes (`smooth_face`, `dynamic_face`, `hybrid`,
  `center`) are untouched and still crop exactly as before — verified by a
  pixel-level test. Silently converting an explicit request into padding
  would be a compatibility break, not an improvement.
- **Fails safe.** Any exception inside the layer is logged and falls through
  to the pre-existing engines unchanged.
- **Grouping is proximity-based**, not a semantic understanding of
  *relationships* ("interviewer + interviewee", "player + ball"). It
  correctly separates far-apart subjects and encloses close ones, which is
  what drives the crop/pad decision, but it does not know *why* two people
  belong together.
- **Not yet done from the spec:** the per-shot strategy split (one decision
  currently covers the clip), predictive lead-the-subject camera movement,
  and the re-optimization loop that repairs a failing candidate rather than
  selecting the best available one. The validation and candidate machinery
  those need now exists; the wiring does not.

### Tests

66 new tests (`tests/test_framing_decision.py`, `tests/test_framing_render.py`)
covering all 15 required scenarios. Writing them caught two real bugs in this
release before it shipped: `crop_necessity` measured only the largest subject
group and rewarded it for "fitting comfortably" while silently abandoning
other subjects; and the no-padding fallback returned `preserve_original` for
wide sources, which is not renderable on a vertical canvas.

## v28.4 — Letterbox stripping, audio cleanup, download resilience

Three targeted robustness/quality fixes, plus one more silently-dead config
bug found while working on them.

- **Letterbox/pillarbox bar stripping (on by default).** Re-uploaded and
  re-encoded source videos frequently arrive padded with black bars. The
  reframing engines previously computed crops against the *full* padded
  canvas, wasting output canvas and letting the bars skew framing. Now
  detected once per clip with ffmpeg's own `cropdetect` (rather than a
  hand-rolled border-brightness heuristic) and stripped consistently in
  both places that matter: the analysis frames each reframing engine
  samples, *and* the final render — so tracking coordinates and the
  rendered output can't disagree. On by default because it's a no-op for
  content without bars: nothing is cropped when nothing is detected, and
  bars under `LETTERBOX_MIN_BAR_PX` (6px) are ignored as rounding noise.
  Verified by rendering a real letterboxed clip and inspecting **output
  pixels** — confirming the bars are genuinely gone (edge rows read the
  real background color, not black) and a known marker inside the content
  area survived in the right place, which is what proves the coordinate
  systems stayed consistent.
- **Optional audio cleanup (`--clean-audio`, off by default).** Chains
  `highpass` (removes sub-80Hz mic rumble, handling noise, HVAC hum) then
  `afftdn` (FFT denoiser for steady room tone / mic hiss), applied *before*
  loudness normalization so the loudnorm measurement isn't skewed by noise
  energy that's about to be removed. Off by default, unlike loudness
  normalization, because aggressive denoising can add artifacts to audio
  that didn't need it. Verified with real signal analysis rather than an
  "it rendered" assertion — decoding both a cleaned and uncleaned render of
  the same noisy source and comparing per-band energy: **−16.9 dB** below
  80Hz, **−10.5 dB** above 4kHz, and **−0.1 dB** in the 300Hz speech band.
  That last number is the important one, and it has its own regression test:
  it's what distinguishes real noise reduction from a filter that merely
  makes everything quieter.
- **YouTube download/metadata retry with exponential backoff.** Previously a
  single dropped connection or transient 5xx killed an entire job — which
  matters much more now that `cli.py --batch` is meant to run unattended.
  Transient failures (timeouts, connection resets, 429/5xx, SSL hiccups)
  are retried; permanent ones (private/removed video, age gate, geo-block,
  members-only, bad URL) fail fast instead of wasting the user's time.
  Permanent markers are deliberately checked *before* transient ones, since
  some permanent errors (a geo-block surfacing as a 403) contain substrings
  that also appear in genuinely transient HTTP failures.
- **Bug: `AI_RANK_RETRIES` was defined twice in `config.py`**, once reading
  `$AI_RANK_RETRIES` and again a few lines later as a hardcoded `2` — so
  the second assignment always won and the environment variable silently
  did nothing. Same class of bug as the dead caption options fixed in
  v28.2. The effective value (2) is unchanged, so this fixes only the
  "env var does nothing" part, not existing behavior. A scan confirmed
  this was the only duplicate constant in the file.

## v28.3 — Reframing for content no face detector covers

Direct follow-up to a request to make reframing handle "any kind of
content" — cartoons, high-motion footage, sports, and specifically named:
IShowSpeed/KSI-style gaming-reaction content. Honest framing up front:
this is real, tested progress within what's achievable using classical
computer vision already available in this environment (OpenCV + contrib,
no network access to fetch a trained model file); it is not a claim of
general scene understanding.

- **Generic saliency fallback for content with no detectable face or
  person** (`modules/reframing.py::_saliency_targets`). The face/body
  cascades are trained on real human faces/bodies — they will never fire on
  a cartoon character, an anime face, or an object. Spectral-residual
  saliency (`cv2.saliency`) is a frequency-domain contrast measure with no
  such assumption baked in, so it gives a genuine "what looks visually
  important here" signal for content those detectors have nothing to say
  about. Used only as a fallback (when zero faces and zero people are
  found), so it never second-guesses a real face/person detection. Testing
  this for real caught two genuine bugs before they shipped: spectral
  saliency highlights *edges*, not filled interiors, so a solid bright
  object initially fragmented into several small disconnected corner
  pieces instead of one region (fixed with a wider merge step); and a
  perfectly flat/textureless frame makes the algorithm degenerate to
  ~uniform output, which without a guard produced a spurious "salient"
  blob from pure FFT boundary noise on every plain background or title
  card (fixed with a variance floor). Both are covered by regression tests.
- **New `animation` content type**, added to the AI's actual classification
  vocabulary (`modules/content_types.py` — the Gemini prompt lists this
  vocabulary directly, so this is a one-place change), with a policy that
  leans on saliency and motion instead of face weight, and `preserve_wide`
  so a saliency bounding box being a rough approximation doesn't clip the
  character. `"cartoon"`/`"anime"` are accepted as aliases.
- **Facecam/corner-overlay detection**
  (`modules/reframing.py::detect_facecam_region`), aimed specifically at
  the IShowSpeed/KSI-style format: gameplay or another feed with a
  reaction facecam fixed in one corner. A real tracked subject's position
  drifts frame to frame; a facecam overlay barely moves at all, so a face
  confined to a tight position cluster in a screen corner across most of a
  clip's sampled frames is a distinctive, checkable signal — unlike a
  normal camera pan, which this deliberately does not fire on (see the
  test suite for the negative cases). When detected, that face's effective
  score is boosted so it competes on equal footing with the gameplay/motion
  in frame instead of being penalized by the normal "off-center" cost. The
  `gaming` policy's face weight was also raised, since gaming content very
  often centers on the reaction, not just the screen.
- **What this does not fix:** no real cartoon/anime *face* detector was
  added — that would need a trained model file (e.g. a dedicated anime-face
  cascade), which isn't bundled with OpenCV and this environment has no
  network access to fetch. Saliency is a genuine, tested improvement for
  that content, but it is a generic "what's visually prominent" signal, not
  a face detector — it won't reliably distinguish "a cartoon character's
  face" from "any other high-contrast object in frame." The pluggable
  `detector` hook already in `estimate_camera_path()` (a strong external
  detector can be passed in and its detections are merged into the same
  pipeline) is the intended integration point if a real model becomes
  available later; it is not itself new in this release, just newly worth
  highlighting given this limitation.
- All of the above is unit-tested — including two real bugs the tests
  caught during development, not just the passing cases — in
  `tests/test_any_content_reframing.py`, and verified against a real
  ffmpeg render where the resulting crop position was checked against the
  actual synthetic content's position, not just "it didn't crash."

## v28.2 — A real "Normal" caption style, and two caption selection bugs

Prompted by a direct question: "does the Normal caption style actually
look normal, with no effects?" It didn't — because it didn't exist. This
found and fixed two real bugs, and added the style that was supposed to be
there:

- **New `subtitle` preset / `static_sentence` layout — a genuinely plain
  caption style.** Every other layout either builds the sentence up
  word-by-word or highlights/pops whichever word is currently being spoken.
  This one renders the full sentence as a single static event: same color,
  same size, for every word, the whole time it's on screen — classic
  subtitle look. Verified directly against the rendered ASS output, not
  just config: one dialogue event per card, identical style codes on every
  word. Color is changeable via six new solid-color themes (`SOLID_WHITE`,
  `SOLID_YELLOW`, `SOLID_RED`, `SOLID_BLUE`, `SOLID_GREEN`, `SOLID_BLACK`) —
  the existing `VIRAL_*`/`NEON`/etc. themes only color an *active* word
  against a fixed white resting color, which doesn't do anything visible on
  a layout that has no active-word state, so they wouldn't have worked here.
- **Bug: "Normal" was never a real preset.** The AI's own output schema
  (`modules/gemini_analyzer.py`) has always listed `"normal"` as a valid
  `caption_preset` and `caption_layout` choice, and the app's UI has always
  offered a "Normal" option in both dropdowns — but no preset or layout
  named `"normal"` ever existed in `modules/captions/config.py`. Every time
  the AI decided a clip called for a plain, understated caption treatment,
  or a person picked "Normal" from either dropdown, `resolve_caption_selection`
  silently substituted the full `"viral"` preset instead, with no error or
  warning. Fixed by mapping `"normal"` (and `"plain"`) to the new `subtitle`
  preset / `static_sentence` layout instead of discarding the choice.
- **Bug: the AI's `"single_active_word"` layout choice was silently
  discarded for most presets.** The AI schema uses the literal
  `"single_active_word"`; this module's actual constant has always been
  `LAYOUT_SINGLE_WORD = "single_word"`. The two never matched, so
  `resolve_caption_selection` treated it as an unrecognized layout and
  fell back to whatever the clip's chosen preset defaults to — only
  coincidentally correct when that preset already happened to default to
  `single_word` (true only for `"cinematic"`). Fixed with an alias.
- Both fixes are verified against `resolve_caption_selection` directly
  (including regression tests confirming existing behavior for every other
  preset/layout combination is unchanged) in
  `tests/test_static_caption_and_selection_fixes.py`, and the new preset is
  verified end-to-end through a real ffmpeg render.

## v28.1 — Reframing routing fixes

A closer look at the reframing engine (prompted by a question about how it
handles two people with visible space between them) turned up a real,
pre-existing wiring problem, which this fixes:

- **The manual "Reframing strategy" dropdown (and the AI's per-clip choice)
  was largely a no-op.** `process_clip` almost always routed clips through
  the generic content-aware engine whenever `content_type` was set — which
  it always is — and that engine never looked at the chosen strategy at all
  except for a `"center"` special case. Meanwhile, a *second*, more capable
  engine already existed in the codebase (`estimate_editorial_focus_track`,
  with real mouth-motion active-speaker detection and explicit two-subject
  gap handling) but was essentially unreachable in normal use. Fixed by:
  - Routing talking-head / two-person / group / reaction content (detected
    from the AI's `content_type` label) to the editorial engine, where the
    strategy and the speaker-detection logic are actually used.
    `should_route_to_editorial()` makes this decision and is unit-tested
    directly; `tests/test_reframing_routing.py` also confirms it via mocked
    calls into `process_clip` itself, not just the standalone function.
  - Making the content-aware engine (used for gaming/sports/screen/action/
    etc.) apply the chosen strategy as a responsiveness multiplier on top of
    each content type's tuned baseline, instead of ignoring it.
  - A fully unreachable third engine (`estimate_focus_track` /
    `estimate_shot_aware_focus_track`) is left in place — a test exercises
    it directly — but is now clearly marked as dead code in a comment
    rather than a silent trap for the next person reading this file.
- **Detection was two different implementations of different quality.** The
  editorial engine already had profile-face detection (with mirroring) and
  a body-cascade/HOG fallback for turned-away or off-angle subjects; the
  content-aware engine had none of that — just a plain frontal-face cascade.
  Extracted the better implementation into `modules/subject_detection.py`
  (avoiding a circular import between the two engines) so both now share it.
  The content-aware engine's `classify_content` also had aliases for only 8
  of the 25 AI content-type labels; broadened to 15 where the mapping is
  unambiguous (left the genuinely ambiguous ones — comedy, finance,
  lifestyle — to fall through to real frame-based classification rather
  than guess).

**What this does not fix, and can't without more than a routing change:**

- **Two people far enough apart that a 9:16 crop can't include both.**
  Cropping 16:9 down to 9:16 physically cannot show subjects wider apart
  than roughly the crop's own width (≈31% of the source frame at the widest
  setting this engine allows) — that's geometry, not a bug. The routing fix
  above gets the *right* engine (with real gap-detection and speaker
  switching) handling this case, but when the gap is too wide even that
  engine has to choose one person or center on the gap; there's no
  split-screen/picture-in-picture fallback in this codebase.
- **Caption accuracy on cross-talk.** Burned-in and sidecar captions are
  only as good as the underlying faster-whisper transcript, which has no
  speaker diarization. If two people talk over each other, the words get
  transcribed into one stream with no speaker attribution — that would need
  a real diarization model (e.g. pyannote.audio), which is a new dependency
  this change doesn't add.
- **True general object/scene understanding.** Detection is still classical
  computer vision (Haar cascades + HOG), not a learned detector — it's
  meaningfully broader now (profile faces, turned-away subjects) but still
  has no concept of e.g. "a dog," "a whiteboard," or a game's HUD.

## v28 — Batch automation, audio polish, and bonus exports

This release focuses on three gaps in v27: everything required clicking through
the UI once per video, audio quality was never actively managed, and clips
shipped with nothing but the MP4. None of this changes existing default
output — every new render-affecting feature is either strictly non-destructive
by default (loudness normalization) or opt-in (pacing tightening).

- **Headless batch pipeline (`modules/pipeline.py`) + `cli.py`.** The
  Streamlit app's YouTube/upload pipeline is now also available as a plain
  Python API and a command-line tool, so it can run unattended (cron, a
  worker process, CI) against a queue of videos instead of one click at a
  time. See `docs/CLI.md`.
  `python cli.py --batch sources.txt --api-key $GEMINI_API_KEY --platform tiktok`
- **Loudness normalization (on by default).** Every rendered clip is
  normalized to -14 LUFS / -1.5 dBTP (the streaming-platform standard target)
  via ffmpeg `loudnorm`, so a quiet source clip and a loud one land at a
  comparable volume instead of forcing the viewer to reach for the volume
  control. This never changes clip duration or timing — only level.
- **Dead-air pacing tightening (opt-in: `tighten_pacing`).** Detects
  internal silences longer than 1.2s (configurable via `PACING_MIN_GAP_TO_CUT`)
  and removes them with a padded jump-cut, the same technique tools like
  Opus Clip / Descript use to tighten talky footage. It's off by default
  because it's an opinionated edit, not a bug fix — turn it on for
  podcast/interview-style sources with real dead air. **Known trade-off:**
  each cut can introduce a small (roughly one audio-frame, <100ms)
  audio/video timing offset right at the cut point; this is inherent to the
  single-pass `select`/`aselect` technique and is a deliberate speed/quality
  trade-off rather than an oversight — for clips with more than a couple of
  cuts, or truly frame-accurate pacing edits, decode-and-recode (e.g.
  `auto-editor`) is more accurate but far slower.
- **SRT/VTT sidecar captions (on by default: `export_subtitles`).** Every
  clip also gets a standard `.srt`/`.vtt` file next to the MP4, generated
  from the exact same word-timing pipeline the burned-in captions use — for
  platforms/workflows that want a real caption track instead of (or in
  addition to) burned-in text.
- **Automatic cover-frame selection (on by default: `export_thumbnail`).**
  Samples several frames from early in each clip, scores them for sharpness
  and face presence, and exports the best one as a `.cover.jpg` — a
  ready-to-upload manual thumbnail instead of whatever frame the platform
  happens to grab.
- **Cross-job analytics ledger.** Every rendered clip appends one line to
  `output/analytics_log.jsonl` (job id, scores, content type, platform,
  reframing strategy, pacing stats). `modules/analytics.summarize()` gives a
  quick "what's scoring highest so far" rollup — bookkeeping, not a claim of
  predictive insight.

**On the "best clipping tool in the world" / "millions of views" framing:**
this release makes the tool materially more capable and more automatable,
and every new feature above is real, implemented, and tested (see
`tests/`, most against real ffmpeg-rendered synthetic video, not mocks).
No tool — this one included — can guarantee virality; what actually gets
views depends on the source content, the platform's algorithm, and posting
strategy, none of which any clipping tool controls. Treat the virality
scores as a ranking signal for picking the best moments in *your* footage,
not a prediction of view counts.

## Running tests

```bash
pip install -r requirements-dev.txt
pytest
```

Most tests are plain `pytest`-style functions; a handful use `tmp_path`/
`monkeypatch` fixtures. If you don't have (or can't install) pytest, the
included `run_all_tests.py` is a small stdlib-only fallback runner that
supports the same fixtures and unittest-style test classes:

```bash
python run_all_tests.py
```

Several test files spin up real synthetic video with `ffmpeg` (no network
needed) and run the actual render pipeline against it — not mocks — so they
take longer than typical unit tests but catch real filter-graph/encoding
bugs. Tests touching `modules.gemini_analyzer` require `pydantic` installed
(see `requirements.txt`); everything else has no such requirement.

## v27 stability / production hardening

This release adds production-oriented safeguards on top of the v26/v23 pipeline:

- Default Gemini model is now `gemini-3.8-flash`, with 3.7/3.6 available in the UI. Gemini 3.7 and 3.8 are current stable Flash models in the Gemini API documentation.
- Viral scoring now tracks additional signals: curiosity, novelty, entertainment, comment potential, rewatch, narrative, payoff, and audio, with content-type-adaptive weighting.
- The analyzer classifies the source into a shared content-type vocabulary and returns topic tags plus a predicted retention curve for each final clip.
- Candidate prefiltering uses an embedding abstraction with a dependency-free deterministic fallback and can be swapped for a sentence-transformer provider later.
- Each generation job gets an isolated disposable workspace (`temp/jobs/<job_id>/...`) so concurrent sessions do not share source/analysis scratch files.
- Structured JSON logging records job/stage timing, render failures, and final outcomes.
- Every rendered clip passes an automatic final quality gate for decode validity, duration, 1080×1920 output, H.264 video, and required audio. A failed candidate is rejected without discarding the rest of the job.
- The UI labels the existing internal score as **Editorial Potential** and labels the curve as a hypothetical viewing-continuity estimate; neither is calibrated nor actual platform analytics. The internal `virality_score` field remains for cache/API backward compatibility.

The Gemini API supports structured outputs with JSON Schema/Pydantic and server-side background execution for long-running interactions; this project uses those capabilities for typed analysis and the final critique. See Google's current Gemini API documentation for model availability and background execution.

## What this version improves

- Gemini **Interactions API** with structured JSON output.
- Multimodal analysis: transcript + sampled video frames.
- Explicit editorial-ranking dimensions: hook, retention hypothesis, emotion, value, visual interest, and context independence; the overall visible label is Editorial Potential, not a measured probability.
- Candidate overlap filtering so the output contains more distinct moments.
- YouTube downloads now **prefer AVC/H.264** and automatically normalize AV1/other codecs to H.264/AAC when needed.
- **FFmpeg-only** frame sampling, cutting, reframing, caption burn-in, and export. MoviePy is no longer required.
- Adaptive 16:9 → 9:16 reframing: Gemini chooses Center, Smooth Face, Dynamic Face, or Hybrid per clip using sampled frames plus a visual-motion estimate.
- **FFmpeg-native scene/shot detection** with configurable cut threshold and minimum shot duration.
- **Shot-aware reframing**: each detected shot gets its own focus track, so face tracking resets cleanly at cuts instead of dragging the previous subject into the next shot.
- Shot boundary context is passed into Gemini so visual pacing and hard cuts can influence clip selection and reframing decisions.
- Manual reframing override in the Streamlit sidebar, with dead-zone smoothing, outlier rejection, movement limits, and edge protection.
- Premium word-by-word captions with selectable presets/layouts, true word-level timing when supplied by the transcription engine, explicit estimated-timing fallback for cue-only subtitles, active-word emphasis/pop animation, and platform-specific safe zones.
- MP4/H.264/AAC export with `yuv420p` and `faststart` for broad platform compatibility.
- Real FFmpeg decode validation before rendering, so corrupted/unsupported downloads fail early with a useful error.
- Cache support for repeated analysis.

## Important expectation

No software can guarantee millions of views. Virality depends on source content, audience, platform distribution, timing, packaging, and many factors outside the generator. This project is designed to improve the **quality and consistency of candidate selection and presentation**.

## Setup (Windows / Python 3.12)

### 1. Create the virtual environment

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```powershell
py -3.12 -m pip install --upgrade pip
```

This project uses **one** OpenCV wheel: `opencv-contrib-python` (for the
optional contrib saliency detector, with a core-OpenCV fallback retained).
Do not keep `opencv-python`, `opencv-python-headless`, or
`opencv-contrib-python-headless` installed alongside it. If you already have
an OpenCV wheel in this virtual environment, remove conflicting wheels first,
then install the project requirements:

```powershell
py -3.12 -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless opencv-contrib-python
py -3.12 -m pip install -r requirements.txt
```

### 3. Install FFmpeg

Using WinGet:

```powershell
winget install -e --id Gyan.FFmpeg
```

Close and reopen PowerShell, then verify:

```powershell
ffmpeg -version
ffprobe -version
```

The app also searches common WinGet locations if FFmpeg is not on PATH.

### 4. Get a Gemini API key

Create a Gemini API key in Google AI Studio. Enter it in the Streamlit sidebar or set `GEMINI_API_KEY` in a `.env` file.

### 5. Run

```powershell
py -3.12 -m streamlit run app.py
```

Optional diagnostic:

```powershell
py -3.12 check_environment.py
```

## Pipeline

```text
YouTube URL
   ↓
Metadata + transcript
   ↓
Download source
   ↓
FFmpeg validation + H.264/AAC normalization
   ↓
Scene / shot detection
   ↓
FFmpeg frame sampling + Gemini multimodal analysis
   ↓
Candidate generation → AI scoring → AI critique → timestamp refinement → diversity/overlap filtering
   ↓
Shot-aware adaptive reframing with AI-selected tracking strategy
   ↓
Transcript-aligned captions
   ↓
FFmpeg H.264/AAC rendering
   ↓
Download-ready clips
```

## Troubleshooting

### MoviePy error

The rendering pipeline no longer depends on MoviePy. If you see an old MoviePy error, make sure you are running this version of the project and restart Streamlit.

### FFmpeg not found

Run:

```powershell
ffmpeg -version
ffprobe -version
```

If both work in a fresh PowerShell but the app cannot find them, run:

```powershell
py -3.12 check_environment.py
```

### A source downloads as AV1

That is okay. The downloader prefers H.264 and the pipeline automatically normalizes unsupported source codecs to H.264/AAC before rendering.

## Architecture

`modules/candidate_engine.py` now performs Unicode-aware sentence grouping and one batched similarity pass per candidate pool. `modules/embeddings.py` defaults to a deterministic lexical/character fingerprint; optional multilingual sentence embeddings require the separate `requirements-embeddings.txt` install and explicit environment opt-in.

Optional embedding settings (all defaults preserve the CPU-safe lightweight path):

```dotenv
CLIP_STUDIO_EMBEDDING_PROVIDER=hash
CLIP_STUDIO_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
CLIP_STUDIO_ALLOW_EMBEDDING_DOWNLOAD=false
```

To use the optional model, install `pip install -r requirements-embeddings.txt`, set `CLIP_STUDIO_EMBEDDING_PROVIDER=sentence-transformers`, and ensure the model is already cached locally. `CLIP_STUDIO_ALLOW_EMBEDDING_DOWNLOAD=true` explicitly permits the model download; it is not enabled by default. The provider runs on CPU unless changed in code. If the optional model cannot load, this job logs a warning and falls back to the deterministic lexical/character provider. No embedding weights are bundled.

```text
app.py
 ├── modules.youtube_handler      # YouTube metadata/download/transcript
 ├── modules.gemini_analyzer      # Gemini structured multimodal ranking
 ├── modules.video_processor      # FFmpeg-native sampling/reframing/captions/rendering
 ├── modules.ffmpeg_utils         # FFmpeg discovery/probing/decoding/transcoding
 └── modules.utils                # UI and helper functions
```

## Stronger clip-selection pipeline

This version intentionally uses two AI passes:

1. Local transcript-aware candidate generation creates overlapping 8–90 second narrative windows from timestamped cues. Similarity uses a fast lexical/character fingerprint by default; it does not claim general semantic understanding.
2. Gemini ranks candidates on hook, retention, emotion, value, visual interest, context, and shareability, while using the selected target platform as part of the selection context.
3. A second Gemini critic checks the shortlist for slow openings, missing payoffs, excessive context dependence, and weak endings, then refines timestamps and creates platform-specific title, hook, caption, CTA, keywords, and hashtags.
4. The renderer performs audio-boundary cleanup, adaptive reframing (center/smooth/dynamic/hybrid), vertical reframing, optional captions, platform safe zones, and final H.264/AAC export.

This improves consistency but cannot guarantee viral performance.

## Platform-aware AI packaging

The selected platform is passed into both AI passes, so clip preference and final packaging can be adapted per platform. The final structured result includes `title`, `hook`, `caption`, `cta`, `keywords`, and `hashtags`. Cache keys include the platform, preventing one platform’s generated copy from being reused for another.

## Platform profiles

The UI lets the user choose a target platform before rendering:

- **TikTok** — 1080×1920, 9:16 vertical, conservative lower caption safe zone.
- **Instagram Reels** — 1080×1920, 9:16 vertical, conservative lower caption safe zone.
- **YouTube Shorts** — 1080×1920, 9:16 vertical, conservative caption safe zone.

The rendering profile controls output dimensions and caption placement rather than relying on one universal setting. TikTok's own creative guidance recommends full-screen 9:16 vertical video, and YouTube documents a 1080p maximum for Shorts; the app therefore uses a 1080×1920 vertical master for all three targets while keeping platform-specific caption margins. citeturn710369search36turn710369search5

## Scene detection + shot-aware reframing

Before AI ranking, the source video is scanned with FFmpeg's scene-change detector. Detected cuts are normalized into stable shot intervals. Gemini receives the shot map as additional visual context, while rendering recomputes the subject focus independently inside every shot. At a hard cut, the previous shot's crop target is not interpolated into the next shot; the new shot starts from its own active subject or center fallback. This is especially important for podcasts, interviews, reactions, gameplay, and multi-person edits where a single continuous tracker can follow the wrong person after a cut.

The detector is configurable through `SHOT_DETECTION_THRESHOLD`, `SHOT_MIN_DURATION`, and `SHOT_DETECTION_TIMEOUT`.

## Current workflow

1. Paste a YouTube URL.
2. Choose **TikTok**, **Instagram Reels**, or **YouTube Shorts**.
3. Choose caption ON/OFF and a caption style.
4. Generate candidates, score them, critique them, and render platform-aware clips.
5. Download the resulting MP4s.


### Narrative Integrity / Story Protection
The clip selector now considers narrative context before ranking a moment. Candidate windows span up to 90 seconds and include a setup/payoff context for AI review, while renderer-side expansion is capped to avoid runaway clip length. Gemini is instructed to preserve setup → development → payoff and expand the clip boundaries when required instead of deleting context.

## v15 performance improvements
- Local prefilter reduces up to 70 generated candidates to a focused AI set (default 28) while preserving temporal diversity.
- Ranking uses up to 8 sampled frames; final critique uses up to 6.
- Final critique receives relevant transcript windows around shortlisted clips instead of repeating the entire 25–30 minute transcript.
- Transient Gemini overload/network failures retry with exponential backoff; deterministic 4xx validation errors are not retried.
- Streamlit shows live analysis progress instead of appearing stuck on a single status message.
- Story completeness remains a hard publishing gate.


### v17 caption/story-boundary fix
The renderer now expands AI clip boundaries to the full transcript cue when a start/end timestamp lands inside spoken text. This prevents clips from ending mid-sentence (for example after “we all”) while preserving the hard 90-second ceiling. Added a regression test for this exact truncation scenario.


### v17 compact narrative guard
Final clips remain complete-story clips, but the system now targets roughly 20–75 seconds and hard-caps at 90 seconds. Boundary alignment uses small expansion budgets so sentence completion does not accidentally turn a concise clip into a long, context-heavy edit.

## Local video uploads

The app now supports two source modes: **YouTube** and **Upload video**.

For uploaded videos, the transcript pipeline is:

1. Validate the media with FFprobe/FFmpeg and normalize it to H.264/AAC MP4.
2. Check for embedded subtitle streams first.
3. If embedded subtitles exist, extract the best matching track and normalize it into the same transcript schema used by YouTube.
4. Transcribe the actual video audio with `faster-whisper` using `word_timestamps=True` as the primary caption source. Embedded subtitles are used only as a fallback when local ASR is unavailable.
5. Cache the normalized transcript under `temp/cache` so repeated generations do not re-transcribe the same upload.
6. Keep the original YouTube cue transcript for Gemini analysis when available, while using the audio-derived word transcript for burned-in captions.
7. Render clips with the existing shot-aware reframing and caption pipeline. Caption timing is driven by actual word timestamps; cue-only subtitle timing is explicitly marked as fallback/estimated.

### Local transcription settings

Environment variables:

```env
LOCAL_WHISPER_MODEL=small
LOCAL_TRANSCRIPT_LANGUAGE=auto
```

The UI also exposes the transcription language selector for uploaded videos. The Whisper backend auto-selects CUDA/Float16 when a CUDA-capable PyTorch install is available, otherwise CPU/Int8 is used.

Install the extra local transcription dependency with:

```bash
pip install -r requirements.txt
```

## Video Engine v22 Notes

The video renderer now uses a single batched FFmpeg frame extraction pass for reframing analysis, with persistent OpenCV face detection plus an upscale/profile-face fallback and HOG full-body fallback for shots where faces are difficult to detect. Reframing state is reset at detected shot boundaries so a subject from a previous shot cannot drag the crop into a new shot. The renderer also uses temporal smoothing/dead-zone limits and a quality-oriented H.264 export profile (CRF 20, `veryfast`) for practical local CPU rendering.

The v22 test pass used a real 56.9s 1920×1080 H.264/AAC sample. A 15s segment was rendered successfully to 1080×1920 H.264/AAC, with shot-aware focus changes across the sample's rapid cuts. The repository test suite passes 23 tests.


### Long-running Gemini critique
The final shortlist critique uses the Gemini Interactions API background execution path by default. It creates a background interaction and polls its status instead of holding one long model request open. Configure with `GEMINI_BACKGROUND_CRITIQUE`, `GEMINI_BACKGROUND_POLL_SECONDS`, `GEMINI_BACKGROUND_MAX_WAIT`, `GEMINI_BACKGROUND_START_RETRIES`, and `GEMINI_BACKGROUND_POLL_RETRIES`. The implementation falls back to the bounded synchronous critique only when the selected model/account rejects background execution.

For `503 service_unavailable` / model high-demand errors, background job creation and status polling use bounded exponential backoff. Defaults are two retries for each phase; see [`docs/GEMINI_503_TROUBLESHOOTING.md`](docs/GEMINI_503_TROUBLESHOOTING.md) for configuration and limits. The app does not silently publish or approve uncritiqued candidates if Gemini remains unavailable.

## Reframing benchmark + quality evaluation

The reframing engine now includes a standalone benchmark layer instead of relying on unit tests as a proxy for visual quality.

### Benchmark dataset

Place externally supplied videos under `benchmarks/<category>/` using folders such as:

```text
benchmarks/
  podcast/
  interview/
  two_person/
  reaction/
  gaming/
  sports/
  screen_recording/
  tutorial/
  presentation/
  action/
  storytelling/
  documentary/
  unknown/
```

Videos are intentionally not bundled. Optional sparse human annotations can be stored as JSON beside a video or under `benchmarks/annotations/`.

Supported annotation fields:

```json
[
  {"start": 12.4, "end": 16.8, "focus": "face"},
  {"timestamp": 24.1, "preferred_crop": {"x": 0.62, "y": 0.51, "scale": 0.78}}
]
```

### Run a benchmark

```powershell
py -3.12 benchmark.py --dataset benchmarks/
```

Reports are written as structured JSON. Optional sparse debug images and camera-path JSON files are emitted under `reports/`.

Useful modes:

```powershell
py -3.12 benchmark.py --dataset benchmarks/ --detector lightweight
py -3.12 benchmark.py --dataset benchmarks/ --detector strong --model yolo11n.pt
py -3.12 benchmark.py --dataset benchmarks/ --ab --model yolo11n.pt
```

The strong detector is optional. The base application does not require Ultralytics. To enable it, install the optional dependency manually:

```powershell
py -3.12 -m pip install ultralytics
```

If the strong detector is unavailable, the benchmark falls back to the lightweight perception path instead of failing the dataset run.

### Metrics

The benchmark records:

- important-region coverage
- subject coverage
- crop stability
- mean/peak camera velocity
- camera acceleration
- direction reversals
- zoom change
- caption-zone overlap
- target-switch rate
- invalid-crop rate
- human focus agreement when annotations exist
- crop IoU, center distance, scale error, and composition error when human crop annotations exist
- an editorial score that summarizes the lower-level metrics without replacing them
- processing FPS, CPU time, and peak process memory

Movement and stability penalties are normalized by content mode so fast sports/action material is not judged by podcast smoothness expectations.

### Editorial selection benchmark

The reframing benchmark below focuses on subject/crop quality. Selection and story-boundary evaluation is a separate, private-data workflow:

```bash
python evaluate_editorial.py \
  --annotations private/editorial-annotations.jsonl \
  --predictions private/editorial-predictions.jsonl \
  --top-k 5 \
  --iou-threshold 0.5 \
  --out reports/editorial-benchmark.json
```

Start from `benchmarks/editorial/annotation.schema.json` and the two JSONL templates in that directory. Annotations should contain only consented/authorized source references, hashes, timecoded human keep/reject highlights, language/genre, a pseudonymous reviewer key, and evidence about independent understandability/setup/payoff. Candidate predictions can carry explicit human review decisions and optional labels for story failures, redundancy, framing/QC failures, caption corrections, repair time, and known provider metrics. Unknown fields stay null/omitted. The report includes language and genre slices; no result is bundled because the repository currently has no licensed/labeled real-video benchmark. See `benchmarks/editorial/README.md` for the label protocol and metric definitions.

### Strong-detector A/B evaluation

`--ab` runs the exact same benchmark twice and compares the baseline lightweight perception path against the optional strong detector path. This is intentionally an empirical comparison: the project should only keep the stronger model in deployments where its measured quality gain justifies its runtime cost.

### Debugging

Each benchmark sample can produce:

- a camera-path JSON report
- selected target counts and focus events
- sparse overlay frames showing detected targets and the selected crop rectangle

The overlays are benchmark/debug artifacts and are never burned into production exports.

### Current evidence

Use representative externally supplied samples for podcasts, interviews, gaming, sports, screen recordings, and animation (along with the other folders above). Include both slow and high-motion material, Arabic/RTL samples, multiple speakers, hard cuts, and content with important material near the frame edges. Save human annotations where quality matters, then compare reports across categories and detector settings.

The repository contains deterministic golden tests for target coverage, crop validity, human agreement calculations, and aggregation. The automated suite is a functional gate, not proof of editor-level quality. No bundled dataset is treated as real-world ground truth, and the project does not claim cross-category production readiness until externally supplied benchmark videos are run and reviewed.

### v27+ premium word-by-word caption engine
The renderer now routes caption generation through `modules.caption_engine`: word timestamp normalization (true word timing when available, explicitly estimated fallback otherwise), intelligent pause/punctuation-aware segmentation, heuristic emphasis detection, configurable layouts, theme/preset styling, active-word pop animation, platform safe margins, and a debug timing mode. The legacy caption helpers remain available for compatibility, while `process_clip()` uses the premium engine for burned-in captions.

## Premium caption engine

`modules/caption_engine.py` is the dedicated caption pipeline:

```text
CaptionEngine
  ├─ normalize_word_timestamps()   # true word timings or explicit estimated fallback
  ├─ detect_emphasis()             # numbers, emotional/important terms, punctuation
  ├─ segment_words()               # pause/punctuation/width-aware grouping
  ├─ CaptionLayoutEngine            # centered, rolling, single-active, highlight-phrase
  ├─ CaptionTheme / PRESETS         # all visual parameters in one configuration surface
  ├─ build_ass_events()             # active-word state + pop animation per word
  └─ write_ass()                    # FFmpeg/libass-compatible burn-in
```

### Centralized configuration

Use `CaptionConfig` or `caption_config_for_preset()` rather than hard-coding visual values:

```python
from modules.caption_engine import caption_config_for_preset, render_events_from_transcript

config = caption_config_for_preset(
    "viral",
    theme="VIRAL_YELLOW",
    layout="highlight_phrase",
    max_words_per_line=4,
    max_visible_words=5,
    safe_margin_bottom=620,
    active_word_scale=1.14,
    emphasis_enabled=True,
)
events, timing_quality, segments = render_events_from_transcript(transcript, config)
```

Supported presets: `viral`, `clean`, `podcast`, `cinematic`, and `high_energy`.
Supported themes: `VIRAL_YELLOW`, `VIRAL_RED`, `VIRAL_BLUE`, `CLEAN_WHITE`, `NEON`, `MINIMAL`, and `HORMOZI_INSPIRED`.
Supported layouts: `centered_word_pop`, `rolling_words`, `single_active_word`, and `highlight_phrase`.

### Timing contract

A transcript entry with usable `words=[{"word", "start", "end"}, ...]` is rendered from those timestamps. Cue-only entries are segmented into deterministic estimated word windows and are reported as `estimated` timing internally. The renderer never uses fixed-duration word timing when accurate word timestamps are available.

### RTL / multilingual behavior

Caption tokens remain Unicode text throughout the engine, punctuation stays attached to its source token, and the ASS layer is UTF-8. Arabic/RTL transcripts therefore use the same timing and layout pipeline without an English-only tokenization rule. Install a font with the required script glyphs and configure `font_family` for the target render host when necessary.

### Debug mode

Set `caption_debug=True` in `CaptionConfig` to append compact word start/end diagnostics to each active-word event during render. This is intended for synchronization troubleshooting and should be disabled for final exports.

### Sample outputs

Generated demonstrations for every production preset are included under `examples/caption_presets/`.


### AI caption preset selection
When Caption preset is set to **AI Auto**, Gemini selects a caption preset and layout per clip using the clip's content type, pacing, tone, language, and visual energy. Manual preset/layout choices still override AI selection.

Available AI presets: Normal, Viral, Clean, Podcast, Cinematic, High Energy.

## Render size/quality optimization

Rendered clips use H.264 CRF with a fast preset plus duration-aware max bitrate ceilings to avoid oversized files while preserving short-form quality. Defaults: CRF 21, fast preset, 6 Mbps up to 30s, 7 Mbps up to 60s, 8 Mbps above 60s, 128 kbps AAC. Override with `RENDER_CRF`, `RENDER_PRESET`, `RENDER_MAXRATE_SHORT`, `RENDER_MAXRATE_MEDIUM`, `RENDER_MAXRATE_LONG`, and `RENDER_AUDIO_BITRATE`.

## Transcript fallback and premium captions

- YouTube captions are used when available for analysis, while local `faster-whisper` transcription is preferred for accurate word-level caption timing.
- When a YouTube video has no usable transcript, the app downloads the video and automatically falls back to local speech recognition. The local transcript then becomes the analysis and caption source.
- When a YouTube transcript exists but local ASR is unavailable, the YouTube transcript remains available as an explicitly estimated caption fallback instead of breaking the job.
- Uploaded videos use local ASR first and embedded subtitles only as a fallback.
- Premium word-by-word captions, Normal captions, AI caption selection/reasoning, context-aware clipping, and context-aware reframing are kept together in the same pipeline.

## Caption / transcript integrity fixes

The current pipeline uses one canonical local Whisper transcript for both AI clipping analysis and caption rendering whenever word-level local ASR succeeds. YouTube captions remain a fallback when local ASR is unavailable. Caption active-word events end at the real `word.end`, with neutral hold events only during pauses. ASS timestamps normalize centisecond carry at minute/hour boundaries.



## Privacy and third-party AI disclosure

Analysis that uses Gemini sends transcript text and a limited sample of video frames to Google for ranking/critique. The Streamlit interface requires an explicit consent checkbox before starting analysis. Do not submit confidential media unless you are authorized to share it with Google. Source downloads, extracted frames, transcripts, and rendered outputs may also be written locally under `temp/` and `output/`; protect those directories and clear them when no longer needed. Gemini Interactions requests set `store=False`, but background-interaction retrieval/retention semantics must be confirmed against the current official API documentation and your project's terms before production deployment. This project does not guarantee provider-side deletion or a specific retention period.

## Supported YouTube links

Use a standard `youtube.com/watch?v=...`, `/shorts/`, `/embed/`, `/live/`, or `youtu.be/<id>` URL. URLs with lookalike hosts, credentials, nonstandard ports, duplicate video IDs, or unrelated query parameters are rejected.

## Testing

Install development dependencies with `pip install -r requirements-dev.txt`, then run `python -m pytest -q`. The full test suite contains FFmpeg/media tests that can take significantly longer than the unit tests; report a timeout as incomplete, not as passing. Focused Arabic segmentation, transcript-correction, embedding fallback, editorial benchmark, pipeline, and QC tests can be run with:

```bash
python -m pytest -q -o addopts='' tests/test_candidate_segmentation.py tests/test_embeddings.py tests/test_transcript_edits.py tests/test_editorial_benchmark.py tests/test_pipeline.py tests/test_post_render_qc.py
```

GitHub Actions runs pytest on Python 3.11. Benchmark claims should only be made from reproducible, annotated source videos and recorded outputs; AI scores are estimates, not predictions of virality. See `docs/TECHNICAL_AUDIT.md` for verified findings and remaining risks.


### Local audio-event discovery signals

The pipeline can optionally perform a cached, CPU-first scan of audio energy using FFmpeg. It reports timestamped RMS/peak heuristics (`energy_spike`, `energy_drop`, and sustained `near_silence`) and can create a limited set of acoustic-transition candidates when speech transcription is absent. These are **not semantic detections**: the system does not infer that a spike is laughter, cheering, excitement, or an impact. Candidate-aligned visual review and editorial validation remain necessary. Disable the pass in Streamlit under **Audio & extras → Use local audio-event signals for discovery**, or use `--no-audio-event-analysis` with `cli.py`.

### Optional sparse visual-motion discovery signals

The shared pipeline can also opt into `sparse_optical_flow_v1`: FFmpeg samples grayscale frames at 1 FPS, scales them to 160×90, and estimates changes in optical-flow magnitude. The detector emits timestamped `motion_spike` proxies only; a spike does **not** establish that an action, reaction, object interaction, gameplay event, or emotion occurred. This experimental pass is **off by default** because it adds a video decode and CPU work. Enable **Analyze sparse visual motion (experimental)** under **Audio & extras** in Streamlit or pass `--visual-motion-analysis` to `cli.py`. Results are cached by source identity/size/duration and participate in analysis cache invalidation.


## Local project persistence and resume (Phase 3)

Successful Streamlit analyses are saved to a local SQLite database at `.shortform_projects/projects.sqlite3`, with a private copy of the normalized source video under `.shortform_projects/media/`. Candidate boundaries, Include/Reject decisions, transcript corrections, pipeline options, and references to rendered exports are preserved when the app closes. Use **Saved projects → Open / resume selected project** in the sidebar to reopen a draft without repeating Gemini analysis. Use **Save & close project** to release temporary preview files while keeping the project. The confirmed **Delete saved project** action removes the project record and its private source copy; previously rendered files in `output/` are not deleted.

Project metadata and source media remain local to this working copy and can consume substantial disk space because the source is copied for durable resume. `.shortform_projects/` is excluded by `.gitignore`; do not commit its database or media. If you move/delete files in `output/`, the project may still contain historical artifact paths that no longer exist.

See `docs/PHASE_3_PROJECT_PERSISTENCE.md` for verification status and limitations. The Streamlit interaction still requires a local smoke test in an environment with dependencies installed.


## Multi-segment timeline editor (Phase 4)

During candidate review, expand **Multi-segment timeline editor** to split a candidate into multiple source intervals, trim a selected piece, remove pieces, reorder output order, reset to the full candidate, and undo/redo changes. Timeline edits are non-destructive: the original file remains unchanged, while the renderer assembles the chosen intervals into a temporary montage and then runs the shared caption, reframing, audio and QC workflow. Each clip exports an `.edl.json` that maps final output timestamps to original source timestamps; SRT/VTT sidecars use that mapping so captions follow jump cuts and manually removed intervals. Timeline pieces are stored in the local project database and restored with saved projects.

## Transcript-driven phrase cuts and waveform review (Phase 5)

During candidate review, expand **Waveform & caption track** to inspect a cached, low-resolution relative RMS waveform and a source-timestamped caption table. The waveform is a visualization of amplitude only; it does not classify speech, emotion, or semantic events. Expand **Transcript editing: correct words or remove phrases** to correct cue text without shifting timestamps, or select timed transcript phrases to remove from the actual picture and audio. Phrase removal subtracts source intervals from the same timeline used by the renderer and EDL; the original source and original transcript remain unchanged. Use timeline **Undo** or **Reset to full clip** to restore removed material. Very short leftover fragments are discarded, and export-duration validation still applies. Waveform generation requires FFmpeg and is cached by source path, modification time, and selected interval.

Every piece must be at least 0.25 seconds; retained material must total 8–90 seconds before final pacing, and overlapping source intervals are rejected to avoid accidentally duplicating dialogue. Reordering is permitted as a creator-controlled editorial choice, but the UI warns that changing source chronology can break setup/payoff or become misleading. Review the assembled preview and story evidence before publishing. The editor is integrated with the Streamlit review UI, but local interaction testing should be completed with dependencies installed; this execution environment could not run Streamlit itself.

See `docs/PHASE_4_TIMELINE_EDITOR.md` for implementation, test coverage, and known limitations.


## Interactive multitrack timeline (Phase 6)

Inside candidate review, expand **Waveform & caption track** and use **Interactive multitrack editor**. The video lane shows retained ranges and removed gaps; the audio lane displays the cached relative RMS waveform; the captions lane shows source-timed cues; and the final lane shows the concatenation/output order. Drag the start/end handles to trim a piece, drag a piece body within the free source-time gap to shift it, and drag output-order blocks to rearrange the sequence. Changes are sent to Python with the current timeline revision, validated against candidate bounds and overlap rules, then committed through the existing Undo/Redo history.

The widget is a repository-local HTML/SVG/JavaScript Streamlit component and adds no new package dependency. The original source stays unchanged; exports still use the canonical EDL to map final time back to source time and keep SRT/VTT synchronized. The waveform is only relative amplitude—not speech/emotion/event recognition. This environment's Python runtime did not include Streamlit or browser automation, so test the actual drag interactions locally before relying on them for a production export. See `docs/PHASE_6_MULTITRACK_TIMELINE.md` for the exact files, verification, and limitations.

## Synchronized timeline playback preview (Phase 7)

Inside **Waveform & caption track → Interactive multitrack editor**, choose **Build synchronized preview**. The app generates a low-resolution local MP4 for the current retained ranges and output order on demand; it does not call Gemini or upload the media. Play/pause updates a playhead across the video, waveform, caption, and output-order lanes. Clicking a kept source-time lane seeks to that source timestamp in the assembled preview; clicking the output-order lane seeks by final output time. A live caption readout follows the mapped source time. Any boundary/order change invalidates the prior preview signature so an old proxy is not presented as matching the current edit. Final export remains on the existing shared FFmpeg render/EDL path; the proxy is for review only. If the active Streamlit runtime cannot register a local media URL, the editor stays available and explains that preview playback is unavailable. See `docs/PHASE_7_SYNCED_TIMELINE_PREVIEW.md` for verification and limitations.
