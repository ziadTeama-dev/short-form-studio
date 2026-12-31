# Preserve Composition Mode — Engineering Implementation Plan

**Project:** Short-Form Clip Studio  
**Feature:** Preserve Composition Mode for animation and cartoon content  
**Document status:** Planning specification — implementation has not started  
**Plan date:** 2027-01-01  
**Owner:** Project engineering  

---

## 1. Purpose

Add a rendering mode that converts landscape or otherwise non-target-ratio cartoon/animation footage into a platform-ready vertical canvas **without cropping, zooming, stretching, or reframing the original foreground video**.

The feature will preserve the original composition by placing the complete source frame in the center of the target canvas and filling the remaining canvas area with a blurred, enlarged duplicate of the same video.

This is a rendering/layout feature, not a new computer-vision feature. The first implementation must not depend on cartoon face detection, person detection, character tracking, scene understanding, or an AI classifier.

The feature must be opt-in and manually selected by the user. Existing framing and rendering behavior must remain unchanged when this mode is not selected.

## 2. Approved Product Decisions

The following choices were explicitly selected and are treated as fixed requirements for the first implementation:

| Decision | Approved choice | Requirement |
|---|---|---|
| Background treatment | Blurred duplicate | Create the background from a duplicate of the same source frames, enlarged to fill the output canvas, cropped as needed, and blurred. |
| Foreground placement | Center | Keep the complete original frame centered on the output canvas. |
| Activation | Manual | The user explicitly chooses Preserve Composition Mode. Do not infer cartoon/animation type automatically. |
| Foreground crop | Disabled | No source content may be cropped from the foreground layer. |
| Foreground zoom | Disabled | No dynamic or automatic zoom is allowed in this mode. |
| Foreground distortion | Disabled | Preserve the source aspect ratio; never stretch the original frame to fill the canvas. |
| Face/character detection | Not required | Do not add a face detector or cartoon-specific model for this feature. |
| Default behavior | Unchanged | Existing modes and defaults must retain their current behavior. |

### Product principle

> Convert the viewing canvas to the target platform format; do not force the original scene composition to become vertical.

The blur is decorative background fill only. The centered foreground is the complete source frame and is the authoritative visual content.

## 3. Scope

### In scope

- A new manually selectable Preserve Composition rendering mode.
- Platform-aware output dimensions/aspect ratio, using the existing platform configuration where available.
- A blurred duplicate background derived from the same clip interval as the foreground.
- A centered, aspect-ratio-preserving foreground layer.
- Caption rendering after final composition, with coordinates based on the final output canvas.
- Preservation of audio, duration, timestamps, frame rate policy, and existing export behavior.
- Unit, integration, rendering, and regression tests.
- Clear user-facing labeling and CLI support if the current CLI architecture supports equivalent options.

### Out of scope for the first implementation

- Automatic detection of cartoons, animation, anime, or other content genres.
- Cartoon face detection, character recognition, speaker-to-character matching, or character tracking.
- Dynamic zoom, pan, subject-following, or any automatic foreground camera movement.
- Generative fill or AI-created background extensions.
- A new video-editing framework or a replacement of the shared pipeline.
- A general-purpose nonlinear editor or a new timeline UI.
- Automatic selection of the mode based on visual analysis.

## 4. Expected User Experience

1. The user selects a source video as they do today.
2. The user selects the output platform/preset as they do today.
3. The user manually chooses **Preserve Composition** from the available composition/framing options.
4. The application displays a short explanation: the full original frame will remain centered; a blurred duplicate will fill the remaining canvas; no automatic crop or zoom will be applied to the foreground.
5. The user reviews the preview and proceeds with the existing clip selection, caption, render, and export workflow.
6. If the selected source already matches the target aspect ratio, the renderer should avoid unnecessary blur/compositing and use a safe no-op/pass-through layout path where compatible with the existing rendering pipeline.

The precise UI location and control type must be chosen after inspecting the current Streamlit interface. Do not create a duplicate setting if an equivalent composition/framing selector already exists.

## 5. Technical Design

### 5.1 Separate composition layout from subject reframing

The implementation must distinguish two separate concerns:

- **Subject reframing:** changing the visible source region or moving a virtual camera to follow a subject.
- **Composition layout:** placing the complete source frame within a target output canvas and designing the unused canvas area.

Preserve Composition is a composition-layout strategy. It must bypass or explicitly disable any automatic foreground crop, subject tracking, camera path, or dynamic zoom operation that could remove source content.

Do not rewrite the existing reframing subsystem. Integrate the new strategy at the narrowest safe point in the existing render-plan/rendering architecture.

### 5.2 Aspect-ratio and output-size handling

- Read the target dimensions/aspect ratio from the selected platform preset or the project's existing output configuration.
- Do not hard-code 1080x1920 as the only supported output size. It may be the initial 9:16 reference profile, but the same layout logic must use the actual configured target dimensions.
- Preserve source display aspect ratio, including sample-aspect-ratio handling where relevant.
- Normalize orientation/rotation metadata before calculating the displayed frame geometry, following the project's current media conventions.
- Ensure encoder-compatible output dimensions where required (for example, even width/height for common 4:2:0 encoders) without changing the displayed aspect ratio.
- Handle different source aspect ratios, including 16:9, 4:3, 1:1, ultrawide, and portrait sources.

### 5.3 Background branch

Build the background from the same decoded and time-trimmed video frames used by the foreground branch.

Expected operations:

1. Scale the source to cover the full target canvas while preserving aspect ratio.
2. Crop only this decorative background branch to the target canvas dimensions.
3. Apply Gaussian blur (initial configurable value; tune during visual evaluation).
4. Optionally reduce brightness and/or saturation slightly to maintain foreground readability.
5. Ensure the background fully covers every output frame and does not expose unintended black borders.

The background must remain synchronized with the source clip. It must not use a different source interval or drift relative to the foreground.

### 5.4 Foreground branch

Expected operations:

1. Use the complete source frame for the selected clip interval.
2. Scale it to fit inside the target canvas while preserving its display aspect ratio.
3. Do not crop, zoom, pan, stretch, or use subject-following transformations.
4. Center it horizontally and vertically on the target canvas.
5. Keep pixel aspect ratio/display aspect ratio correct.

The foreground is the source-preservation layer. Any crop applied to the background duplicate must never leak into the foreground branch.

### 5.5 Compositing and processing order

The intended logical render order is:

1. Resolve the source clip's exact start/end interval.
2. Apply the same trim/timestamp basis to the video branches.
3. Split/decode the clip frames once where practical, then construct background and foreground branches.
4. Build the blurred background.
5. Build the centered foreground.
6. Composite foreground over background.
7. Apply captions/subtitles using final output-canvas coordinates.
8. Apply the existing audio processing options, preserving synchronization.
9. Encode using the project's existing codec/container/profile behavior.
10. Run output validation and visual quality checks.

The exact FFmpeg filter graph and filter ordering must be confirmed against the current renderer implementation before coding. Avoid assuming that a standalone filter snippet can be inserted unchanged into the production pipeline.

### 5.6 Captions and safe zones

- Captions must be rendered after composition so their layout is based on the final output dimensions.
- Preserve existing caption text, timing, language, styling, and export settings.
- Respect the selected platform's safe zones and current caption layout behavior.
- Do not assume the unused space below/above the foreground is always sufficient for captions. Source aspect ratios vary.
- If a caption cannot be placed without covering critical foreground content, use the existing caption layout/fallback behavior or display a warning; do not silently change the source framing.
- Keep SRT/VTT sidecar timing consistent with the rendered clip.

### 5.7 Audio and timing

- Preserve source audio unless the user has enabled existing audio options.
- Preserve the exact clip duration and synchronization between foreground, background, captions, and audio.
- Handle clips with no audio according to existing pipeline behavior.
- Do not introduce additional audio streams when splitting video for the background/foreground effect.
- Respect the project's current handling of variable-frame-rate media, time bases, and timestamp resets; verify these before implementation.

## 6. Proposed Configuration Contract

The following is a conceptual contract, not an instruction to add these exact fields before inspecting the existing configuration models. Reuse existing enums/dataclasses/options if equivalent ones already exist.

```python
@dataclass
class CompositionOptions:
    mode: str = "standard"                 # existing behavior by default
    background: str = "blur"               # approved Preserve Composition background
    foreground_position: str = "center"    # approved placement
    blur_sigma: float = 22.0               # initial tunable value, not final quality setting
    background_brightness: float = -0.12   # initial tunable value
    background_saturation: float = 0.8     # initial tunable value
    preserve_source_aspect_ratio: bool = True
    allow_foreground_crop: bool = False
    allow_dynamic_zoom: bool = False
```

### Contract requirements

- The default mode must preserve current behavior.
- Preserve Composition must force foreground crop and dynamic zoom off, not merely rely on UI defaults.
- The configuration must be validated at the pipeline boundary.
- Invalid combinations should fail clearly or be normalized safely; they must not silently enable crop/zoom.
- The same effective options must reach Streamlit and CLI through the shared pipeline.
- Avoid adding redundant flags if the current architecture has a stronger strategy/policy abstraction.

## 7. Implementation Phases and Status

Status meanings:

- **DONE:** completed and verified in the current repository/runtime.
- **IN PROGRESS:** implementation is actively underway and partially verified.
- **PENDING:** not implemented yet.
- **BLOCKED:** cannot proceed until a named dependency or decision is resolved.

At the time this document was created, no implementation code for Preserve Composition Mode had been changed. The plan/documentation is the only completed deliverable in this task.

### Phase 0 — Planning and repository baseline

**Status: IN PROGRESS — specification drafted; live repository baseline still pending.**

Tasks:

- [x] Record the approved visual and interaction decisions.
- [x] Define feature scope and explicitly list what will not be built.
- [x] Define the intended rendering behavior and high-level processing order.
- [x] Define the implementation phases and acceptance criteria.
- [ ] Inspect the current repository working tree and active branch.
- [ ] Inspect the current `app.py`, `cli.py`, configuration/options models, shared pipeline, renderer, framing modules, caption modules, output quality-control code, and relevant tests.
- [ ] Locate the actual current render-plan/filter-graph creation points.
- [ ] Record a clean baseline test result for relevant existing tests before changing code.
- [ ] Confirm the current platform output-dimension source and current crop/pad behavior.
- [ ] Confirm the existing treatment of rotation metadata, sample aspect ratio, variable frame rate, and audio synchronization.

Deliverable:

- This planning document, updated with verified repository paths, current contracts, baseline test commands/results, and any necessary design corrections before implementation begins.

**Gate:** Do not begin feature implementation until this phase's repository inspection and baseline are recorded. If the current code contradicts this document, update the document first and explain the change.

### Phase 1 — Architecture integration and configuration contract

**Status: PENDING.**

Tasks:

- [ ] Identify the smallest extension point in the current shared rendering architecture.
- [ ] Add or extend the composition/framing strategy contract without duplicating pipeline logic.
- [ ] Add Preserve Composition as an explicit manual option.
- [ ] Keep the existing strategy as the default.
- [ ] Make no foreground crop/zoom an enforced invariant for Preserve Composition.
- [ ] Pass the selected platform output dimensions into the render plan.
- [ ] Preserve compatibility with existing `PipelineOptions`/result contracts or their current equivalents.
- [ ] Add focused tests for option validation, defaults, and mode propagation.

Deliverable:

- A validated render-plan/configuration path that selects Preserve Composition but does not yet claim the final renderer is complete.

Acceptance criteria:

- Existing default behavior is unchanged.
- Preserve Composition is selected only when explicitly requested.
- The selected mode and target dimensions reach the renderer through the existing shared pipeline.
- Invalid configurations cannot enable foreground crop or dynamic zoom.

### Phase 2 — Preserve Composition FFmpeg renderer

**Status: PENDING.**

Tasks:

- [ ] Implement a testable filter-graph/render-plan builder for background and foreground branches.
- [ ] Build the background using scale-to-cover, background-only crop, blur, and optional visual attenuation.
- [ ] Build the foreground using scale-to-fit, aspect-ratio preservation, and center placement.
- [ ] Composite the foreground over the background at the configured target dimensions.
- [ ] Ensure the foreground branch cannot inherit crop/zoom filters from the existing auto-reframing path.
- [ ] Keep the two branches on the same clip interval and timestamp basis.
- [ ] Preserve audio routing and synchronization.
- [ ] Handle rotation/display metadata and sample aspect ratio consistently with the current pipeline.
- [ ] Handle encoder constraints such as even dimensions without distorting the source.
- [ ] Add clear errors/fallback behavior if the requested composition cannot be rendered safely.

Deliverable:

- A renderer path that produces the intended background + centered full-frame foreground result for a single clip.

Acceptance criteria:

- The final canvas has the selected platform dimensions.
- The foreground contains the full source image at every sampled output frame.
- The foreground is centered and not stretched.
- Only the decorative background branch is cropped.
- The background fills the canvas and is visibly blurred.
- Audio/video durations and synchronization remain correct.

### Phase 3 — Shared pipeline, Streamlit, and CLI integration

**Status: PENDING.**

Tasks:

- [ ] Pass the selected composition mode through the shared pipeline used by the application and CLI.
- [ ] Add a manual Preserve Composition choice to the existing Streamlit workflow at the appropriate stage.
- [ ] Explain the effect to users in concise UI help text.
- [ ] Add CLI support only through the existing option/argument conventions; do not create a separate rendering implementation.
- [ ] Preserve existing platform, caption, audio, debug, export, and manual/automatic reframing controls.
- [ ] Ensure the selected mode is recorded in output manifests/metadata if the current manifest schema supports render settings.
- [ ] Ensure per-clip failures remain isolated and user-readable.

Deliverable:

- An end-to-end user-selectable mode available through the existing supported entry points.

Acceptance criteria:

- A user can explicitly select Preserve Composition in the UI.
- CLI and UI produce equivalent rendering behavior for equivalent options.
- Existing controls remain available and retain their meaning.
- The mode is never silently selected based on an unverified content-type guess.

### Phase 4 — Caption integration and output quality control

**Status: PENDING.**

Tasks:

- [ ] Confirm captions are applied after final canvas composition.
- [ ] Ensure caption coordinates use output-canvas dimensions.
- [ ] Preserve word timing, subtitle sidecars, RTL behavior, and existing caption presets.
- [ ] Validate caption bounds and platform safe zones for the new mode.
- [ ] Add a QC signal for missing/incorrect output dimensions or unexpected foreground geometry where deterministically measurable.
- [ ] Add a warning path for cases where captions may obscure important foreground material and automatic correction cannot be proven safe.
- [ ] Keep technical hard failures separate from advisory visual-review warnings.

Deliverable:

- Captioned Preserve Composition output with final-canvas-aware layout and explicit QC results.

Acceptance criteria:
- Captions are positioned relative to the final vertical canvas.
- Captions and sidecar timing remain synchronized.
- Existing language and RTL behavior is not regressed.
- QC does not report a clip as visually correct merely because FFmpeg exited successfully.

### Phase 5 — Test coverage, regression, and performance evaluation

**Status: PENDING.**

Tasks:

- [ ] Unit-test the composition/render-plan builder independently of external AI APIs.
- [ ] Generate synthetic source videos with identifiable visual markers near all four corners and edges.
- [ ] Verify that all foreground markers remain visible in the output.
- [ ] Verify foreground scale and center placement mathematically or through sampled output frames.
- [ ] Verify that the background fills the target canvas and that blur is applied only to the background branch.
- [ ] Test landscape, square, portrait, 4:3, 16:9, and ultrawide inputs where supported.
- [ ] Test a source already matching the target aspect ratio.
- [ ] Test odd input dimensions, rotation metadata, non-square sample aspect ratio, and variable-frame-rate media where supported by the current pipeline.
- [ ] Test audio-present and audio-absent clips.
- [ ] Test clip start/end boundaries and more than one clip in a batch.
- [ ] Test captions, subtitle sidecars, and final output dimensions.
- [ ] Run existing framing, rendering, pipeline, CLI, caption, and quality-control regression tests.
- [ ] Run the full available test suite and record exact pass/fail/skip counts and command output.
- [ ] Measure render-time and memory impact against the existing baseline before attempting optimization.
- [ ] Inspect representative real cartoon/animation outputs manually; synthetic tests alone cannot establish visual quality.

Deliverable:

- A reproducible test report with exact commands, results, known limitations, and sample output review notes.

Acceptance criteria:

- No regression in existing default rendering or other framing modes.
- No foreground content loss in the synthetic preservation tests.
- No unwanted foreground crop, zoom, or distortion.
- Audio, captions, and clip boundaries remain synchronized.
- Any unsupported media edge case is reported explicitly rather than silently producing a misleading result.
- Performance impact is measured and documented.

### Phase 6 — Documentation and release readiness

**Status: PENDING.**

Tasks:

- [ ] Update README/user documentation with the behavior and limitations of Preserve Composition Mode.
- [ ] Document the manual selection workflow and supported target ratios.
- [ ] Document how the blurred background is generated and clarify that the foreground remains uncropped.
- [ ] Document known limitations and fallback behavior.
- [ ] Update configuration/CLI help and manifest documentation where applicable.
- [ ] Update this plan's status table and completion notes based only on verified implementation and tests.
- [ ] Provide a final implementation report listing files changed, tests run, results, and deferred work.

Deliverable:

- Release-ready feature documentation and an accurate implementation handoff.

Acceptance criteria:

- Documentation matches actual behavior.
- Every phase is marked DONE only after its acceptance criteria are verified.
- The final report distinguishes implemented behavior from unverified assumptions and known limitations.

## 8. Global Test Matrix

| Area | Test case | Expected result |
|---|---|---|
| Landscape input | 16:9 source to 9:16 output | Entire source visible, centered; blurred background fills remaining canvas |
| Standard input | 4:3 source to 9:16 output | Entire source visible, centered; no distortion |
| Square input | 1:1 source to 9:16 output | Entire source visible, centered; no distortion |
| Ultrawide input | 21:9 source to 9:16 output | Entire source visible, centered; background fills canvas |
| Portrait input | 9:16 source to 9:16 output | No unnecessary background treatment or visual change |
| Foreground geometry | Distinct markers at source corners/edges | All markers remain visible in foreground |
| Background geometry | Background at all output edges | No unintended empty/black regions |
| Blur isolation | Compare foreground and background regions | Blur affects only the background branch |
| Aspect ratio | Compare source and foreground display ratio | No stretching or distortion |
| Position | Measure foreground bounds | Centered within configured tolerance |
| Crop/zoom policy | Inspect render graph and output | No foreground crop, pan, or dynamic zoom |
| Timing | Clip with known start/end | Output duration and boundaries remain correct |
| Audio | Audio-present source | Audio remains synchronized and current audio options still apply |
| Silent source | Source without audio | Output follows existing silent-video behavior |
| Captions | Burned-in captions enabled | Captions use final canvas coordinates and safe zones |
| Sidecars | SRT/VTT export enabled | Subtitle timing remains aligned with output clip |
| Compatibility | Existing/default mode | Existing output behavior remains unchanged |
| Batch | Multiple clips, one failure | Successful clips remain available; failure is isolated |

## 9. Risks and Mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Existing renderer applies one filter graph per clip | The current pipeline may have render-plan constraints that conflict with branch-based composition | Inspect the actual renderer first; build the smallest compatible extension and test per-shot behavior. |
| Existing auto-reframing runs before composition | It could crop the foreground before the new mode receives it | Explicitly bypass/disable foreground reframing for Preserve Composition and test the final pixels. |
| Rotation or sample-aspect-ratio metadata | Naive dimensions can lead to wrong scaling or sideways/distorted output | Reuse the project's established media-probing and orientation normalization path. |
| Variable frame rate and timestamp handling | Two branches may drift or produce duration mismatches | Use a shared trim/timebase strategy and integration tests with representative media. |
| Caption placement | The foreground may occupy different vertical regions depending on source ratio | Use final-canvas-aware caption layout and issue review warnings when safety cannot be guaranteed. |
| Extra rendering cost | A second visual branch and blur can increase CPU/GPU and memory usage | Establish baseline first; measure before optimizing; avoid unnecessary repeated decoding. |
| UI/CLI behavior divergence | Separate paths could render differently | Pass options through the shared pipeline and use the same renderer. |
| False claim of full support | Some media formats or edge cases may not be covered | Document tested formats and fail clearly for unsupported cases. |

## 10. Decisions That Must Be Verified Before Implementation

These are not user decisions still awaiting approval; they are codebase facts that must be inspected:

- Where platform output dimensions are currently defined and how they are passed to FFmpeg.
- Whether the renderer already supports composition/layout strategies or only framing actions.
- Whether clip trimming occurs before or inside the current FFmpeg filter graph.
- How rotation metadata and sample aspect ratio are normalized today.
- How current caption rendering is attached to the video filter graph.
- Whether rendering uses one graph per full clip or segmented per-shot rendering in the current branch.
- How audio is mapped and timestamp handling is performed.
- How CLI flags map to shared `PipelineOptions` or their current equivalent.
- Which existing tests are fast, slow, media-dependent, or optional.

If any current implementation detail differs from earlier audit notes, the live repository is authoritative and this document must be updated before code changes.

## 11. Current Implementation Status — Explicit Ledger

| Item | Status | Notes |
|---|---|---|
| User decisions recorded | DONE | Blur background, centered foreground, manual activation. |
| Feature scope and non-goals documented | DONE | No cartoon detector, no face recognition, no dynamic zoom. |
| Phase breakdown written | DONE | Phases 0–6 are defined above. |
| Acceptance criteria and test matrix written | DONE | Verification requirements are specified. |
| Current repository inspected for this feature | PENDING | Must be performed from the active project checkout before implementation. |
| Baseline tests run for this feature | PENDING | No new baseline test run was performed while creating this document. |
| Configuration changes | NOT IMPLEMENTED | No code changed. |
| FFmpeg renderer changes | NOT IMPLEMENTED | No code changed. |
| Shared pipeline integration | NOT IMPLEMENTED | No code changed. |
| Streamlit UI changes | NOT IMPLEMENTED | No code changed. |
| CLI changes | NOT IMPLEMENTED | No code changed. |
| Caption integration | NOT IMPLEMENTED | No code changed. |
| Quality-control changes | NOT IMPLEMENTED | No code changed. |
| New tests | NOT IMPLEMENTED | No code changed. |
| Regression/full-suite validation | NOT IMPLEMENTED | No tests run for this implementation. |
| README/release documentation | NOT IMPLEMENTED | This plan is the only new project artifact. |

## 12. Change Log

### 2027-01-01 — Initial planning specification

- Created this implementation plan before modifying project code.
- Recorded the approved decisions: blurred duplicate background, centered original foreground, manual activation.
- Defined phases 0–6, technical requirements, acceptance criteria, test matrix, risks, and an explicit implementation ledger.
- **No source files, configuration files, tests, or runtime behavior were modified.**

---

## 13. Implementation Rule

**Do not implement any feature code until Phase 0 is complete and this document has been updated with the verified current repository architecture and baseline test results.**

After each phase:

1. Update the relevant checkboxes.
2. Change its status only when the stated acceptance criteria are met.
3. Record the exact files changed.
4. Record the exact tests/commands run and their results.
5. Record unresolved issues and deferred work.
6. Do not mark a phase DONE based only on code being written or a command returning successfully; verify the output behavior.
