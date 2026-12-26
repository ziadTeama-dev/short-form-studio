"""The framing decision layer.

This is the stage the previous engine did not have. Before it existed, the
pipeline went straight from "here are some targets" to "find the best 9:16
crop" -- crop was never in question, only *where* to crop. The consequences
were structural, not tunable:

  * A 16:9 source can only ever be cropped to ~31.6% of its width (see
    ``reframing._crop_rect_normalized`` with ``REFRAME_MIN_SCALE = 1.0``), so
    any two subjects further apart than that were unframeable -- the engine
    would silently centre on the empty gap between them.
  * Already-vertical content was put through the whole crop pipeline anyway.
  * A wide cinematic shot with information spread across the frame was
    cropped as aggressively as a centred talking head.

This module answers "*should* we crop, and if so how" before anything tries
to answer "where". It is deliberately pure (no OpenCV, no ffmpeg, no I/O):
every function takes normalized geometry and returns data, which makes the
decision logic directly unit-testable without rendering video.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .targets import PRESERVE_CATEGORIES, SUBJECT_CATEGORIES, TrackedTarget


class PaddingStyle(str, Enum):
    """How the non-crop canvas is filled around the preserved content."""
    BLURRED = "blurred"      # blurred zoom-fill of the same frame (default)
    SOLID_DARK = "solid_dark"  # flat dark bars
    SOLID_LIGHT = "solid_light"  # flat light bars


def choose_padding_style(targets: list["TrackedTarget"]) -> str:
    """Pick a background treatment that keeps the source content dominant.

    A blurred copy of the frame reads as full-bleed on a phone and is the
    right default for photographic content. It is the wrong choice for
    screen/UI-heavy material: blurring a slide or a game HUD produces a
    smeared, busy field of the same high-contrast text that competes with the
    real thing. Flat bars are calmer and keep attention on the content.
    """
    preserve_area = sum(
        t.bbox[2] * t.bbox[3] for t in targets
        if t.category in PRESERVE_CATEGORIES and t.importance >= 0.3
    )
    if preserve_area >= 0.35:
        return PaddingStyle.SOLID_DARK.value
    return PaddingStyle.BLURRED.value


class FramingAction(str, Enum):
    """What the engine decided to actually do with the shot."""
    PRESERVE_ORIGINAL = "preserve_original"   # already well framed; don't touch composition
    STATIC_REFRAME = "static_reframe"         # one fixed crop for the whole shot
    DYNAMIC_REFRAME = "dynamic_reframe"       # moving camera that follows subjects
    PAD = "pad"                               # fit-and-pad instead of destroying content
    CENTER_CROP = "center_crop"               # plain centred crop (legacy/explicit)


@dataclass
class FramingDecision:
    """Structured output of the decision stage.

    Passing this instead of bare x/y/scale is the point: downstream stages can
    see *why* a framing was chosen (and what must be preserved), which is what
    makes validation and candidate comparison possible at all.
    """
    action: str
    confidence: float
    crop_required: bool
    tracking_required: bool
    reason: str = ""
    crop_necessity: float = 0.0
    selected_target_ids: list[int] = field(default_factory=list)
    preserve_text: bool = False
    preserve_subjects: bool = True
    desired_subject_scale: float = 0.0
    max_zoom: float = 1.18
    min_coverage_width: float = 0.0   # normalized source width the group needs
    min_coverage_height: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def is_crop(self) -> bool:
        return self.action in {
            FramingAction.STATIC_REFRAME.value,
            FramingAction.DYNAMIC_REFRAME.value,
            FramingAction.CENTER_CROP.value,
        }


@dataclass
class GroupRegion:
    """Minimum region that keeps a related group of subjects visible."""
    x: float
    y: float
    w: float
    h: float
    target_ids: list[int] = field(default_factory=list)

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


def group_subjects(
    targets: list[TrackedTarget],
    *,
    max_gap: float = 0.34,
    min_importance: float = 0.18,
) -> list[list[TrackedTarget]]:
    """Cluster subjects into related groups by horizontal proximity.

    The previous engine took a weighted average over the top target plus any
    companions within a score threshold, regardless of where they were. For
    two speakers on opposite sides of a wide frame that produces a crop
    centred on the empty space between them -- both subjects clipped, nobody
    framed. Grouping first lets the caller ask the different and correct
    question: "what is the smallest region that actually contains a related
    group?"

    ``max_gap`` is the largest normalized edge-to-edge horizontal gap that
    still counts as "these belong together". Beyond it they are separate
    groups and the caller must choose between them (or pad) rather than
    splitting the difference.
    """
    subjects = sorted(
        (t for t in targets if t.category in SUBJECT_CATEGORIES and t.importance >= min_importance),
        key=lambda t: t.center[0],
    )
    if not subjects:
        return []
    groups: list[list[TrackedTarget]] = [[subjects[0]]]
    for target in subjects[1:]:
        prev = groups[-1][-1]
        prev_right = prev.bbox[0] + prev.bbox[2]
        gap = target.bbox[0] - prev_right
        if gap <= max_gap:
            groups[-1].append(target)
        else:
            groups.append([target])
    return groups


def enclosing_region(targets: list[TrackedTarget], *, margin: float = 0.04) -> GroupRegion | None:
    """Smallest padded box containing every given target."""
    if not targets:
        return None
    x1 = min(t.bbox[0] for t in targets)
    y1 = min(t.bbox[1] for t in targets)
    x2 = max(t.bbox[0] + t.bbox[2] for t in targets)
    y2 = max(t.bbox[1] + t.bbox[3] for t in targets)
    x1, y1 = max(0.0, x1 - margin), max(0.0, y1 - margin)
    x2, y2 = min(1.0, x2 + margin), min(1.0, y2 + margin)
    return GroupRegion(x1, y1, max(1e-6, x2 - x1), max(1e-6, y2 - y1), [t.track_id for t in targets])


def max_crop_width(source_ratio: float, target_ratio: float = 9.0 / 16.0) -> float:
    """Widest fraction of source width a full-height target-ratio crop can keep.

    For 16:9 → 9:16 this is ~0.316. Anything that must span more of the frame
    than this *cannot* be cropped to fit, no matter where the crop is placed.
    This single number is what the old engine had no way to reason about.
    """
    if source_ratio <= 0:
        return 1.0
    return float(min(1.0, target_ratio / source_ratio))


def crop_necessity(
    targets: list[TrackedTarget],
    source_ratio: float,
    *,
    target_ratio: float = 9.0 / 16.0,
    already_vertical_tolerance: float = 0.08,
) -> tuple[float, str, dict]:
    """Score in [0, 1]: how much would cropping *improve* this shot?

    High (→1): a centred/offset subject in a wide frame with little else of
    value; cropping concentrates attention and loses nothing important.
    Low (→0): information spread across the frame, important text/UI near the
    edges, subjects too far apart to enclose, or the source already close to
    the target aspect ratio.

    Returns ``(score, reason, evidence)``. ``evidence`` is returned so callers
    and tests can inspect *why* rather than trusting an opaque number.
    """
    evidence: dict = {}
    max_w = max_crop_width(source_ratio, target_ratio)
    evidence["max_crop_width"] = max_w

    # --- Already the right shape: reframing has nothing to offer. -----------
    if source_ratio <= target_ratio * (1.0 + already_vertical_tolerance):
        evidence["already_vertical"] = True
        return 0.0, "source is already at or near the target aspect ratio", evidence
    evidence["already_vertical"] = False

    subjects = [t for t in targets if t.category in SUBJECT_CATEGORIES]
    preserve = [t for t in targets if t.category in PRESERVE_CATEGORIES]
    evidence["subject_count"] = len(subjects)
    evidence["preserve_count"] = len(preserve)

    score = 0.55  # neutral prior: cropping is usually *somewhat* helpful for wide→tall
    reasons: list[str] = []

    if not subjects:
        # Nothing subject-like to concentrate on. Cropping is then mostly a
        # gamble on saliency, so bias away from aggressive reframing.
        score -= 0.20
        reasons.append("no confident subject detected")
    else:
        groups = group_subjects(subjects)
        evidence["group_count"] = len(groups)
        largest = max(groups, key=len)
        region = enclosing_region(largest)
        evidence["group_width"] = region.w if region else 0.0

        # How much of the *total* subject importance would a single crop have
        # to abandon? Measuring only the chosen group is what made the old
        # reasoning wrong here: framing one of two far-apart speakers "fits
        # comfortably" while silently discarding the other one.
        full_span = enclosing_region(subjects)
        evidence["full_subject_span"] = full_span.w if full_span else 0.0
        total_importance = sum(max(0.05, t.importance) for t in subjects)
        kept_importance = sum(max(0.05, t.importance) for t in largest)
        abandoned = 1.0 - (kept_importance / max(1e-6, total_importance))
        evidence["abandoned_importance"] = abandoned

        if full_span is not None and full_span.w > max_w and abandoned > 0.01:
            # A crop physically cannot hold every subject; it must drop some.
            # Scale the penalty by how much is lost, so dropping a minor
            # bystander stays cheap while dropping a co-equal speaker is not.
            score -= min(0.50, 0.20 + abandoned * 0.60)
            reasons.append(
                f"a vertical crop would abandon {abandoned:.0%} of subject importance"
            )
        elif region is not None:
            if region.w <= max_w * 0.75:
                # Comfortably enclosable -- the ideal crop case.
                score += 0.28
                reasons.append("subject group fits comfortably in a vertical crop")
            elif region.w <= max_w:
                score += 0.10
                reasons.append("subject group just fits a vertical crop")
            else:
                # Physically unframeable even as a single group.
                overflow = (region.w - max_w) / max(1e-6, max_w)
                score -= min(0.45, 0.25 + overflow * 0.25)
                reasons.append("subject group is wider than any vertical crop can contain")

        # A large, dominant subject is a strong crop signal.
        biggest = max(subjects, key=lambda t: t.area)
        evidence["largest_subject_area"] = biggest.area
        if biggest.area >= 0.045:
            score += 0.12
            reasons.append("dominant subject present")

    # --- Edge-anchored information that a crop would destroy. ---------------
    endangered = [
        t for t in preserve
        if t.importance >= 0.3 and (t.bbox[0] < 0.18 or (t.bbox[0] + t.bbox[2]) > 0.82)
    ]
    evidence["endangered_preserve_regions"] = len(endangered)
    if endangered:
        score -= min(0.35, 0.16 * len(endangered))
        reasons.append("important text/screen content near frame edges")

    # Wide screen/UI regions (gameplay HUD, slides, browser windows) are
    # information surfaces: a narrow crop guts them.
    wide_screens = [t for t in preserve if t.bbox[2] > max_w * 1.35 and t.importance >= 0.3]
    evidence["wide_preserve_regions"] = len(wide_screens)
    if wide_screens:
        score -= 0.22
        reasons.append("wide screen/UI region would be largely cropped away")

    score = float(max(0.0, min(1.0, score)))
    reason = "; ".join(reasons) if reasons else "default wide-to-vertical reframing"
    return score, reason, evidence


def decide_framing(
    targets: list[TrackedTarget],
    source_ratio: float,
    *,
    target_ratio: float = 9.0 / 16.0,
    motion_energy: float = 0.0,
    allow_padding: bool = True,
    crop_threshold: float = 0.42,
    preserve_threshold: float = 0.20,
    max_zoom: float = 1.18,
) -> FramingDecision:
    """Decide *whether* and *how* to reframe, before deciding *where*.

    Thresholds are intentionally asymmetric. Between ``preserve_threshold``
    and ``crop_threshold`` the engine pads rather than crops: in that band the
    evidence says a crop would lose real information but the content still
    needs to reach a vertical canvas, and padding is the only option that
    doesn't throw content away. Cropping is the destructive choice, so it must
    clear a genuinely higher bar than not cropping.
    """
    necessity, reason, evidence = crop_necessity(
        targets, source_ratio, target_ratio=target_ratio
    )
    subjects = [t for t in targets if t.category in SUBJECT_CATEGORIES]
    preserve_text = any(
        t.category in PRESERVE_CATEGORIES and t.importance >= 0.3 for t in targets
    )

    # --- Already vertical: first-class case, not an edge case. --------------
    if evidence.get("already_vertical"):
        return FramingDecision(
            action=FramingAction.PRESERVE_ORIGINAL.value,
            confidence=0.95, crop_required=False, tracking_required=False,
            reason=reason, crop_necessity=necessity, preserve_text=preserve_text,
            max_zoom=1.0,
            notes=["source already matches target aspect; skipping reframe analysis"],
        )

    groups = group_subjects(subjects)
    largest_group = max(groups, key=len) if groups else []
    region = enclosing_region(largest_group)
    selected_ids = [t.track_id for t in largest_group]
    min_w = region.w if region else 0.0
    min_h = region.h if region else 0.0

    # --- Too little benefit to justify a destructive crop. ------------------
    if necessity < preserve_threshold:
        if allow_padding:
            return FramingDecision(
                action=FramingAction.PAD.value,
                confidence=float(0.60 + 0.35 * (preserve_threshold - necessity)),
                crop_required=False, tracking_required=False, reason=reason,
                crop_necessity=necessity, selected_target_ids=selected_ids,
                preserve_text=preserve_text, max_zoom=1.0,
                min_coverage_width=min_w, min_coverage_height=min_h,
                notes=["cropping would remove more information than it gains"],
            )
        # Padding unavailable and the source is wider than the target (the
        # already-vertical case returned above), so the frame physically has
        # to lose width to reach a vertical canvas. "Preserve original" isn't
        # renderable here -- the honest fallback is the least-destructive crop.
        return FramingDecision(
            action=FramingAction.STATIC_REFRAME.value, confidence=0.40,
            crop_required=True, tracking_required=False, reason=reason,
            crop_necessity=necessity, selected_target_ids=selected_ids,
            preserve_text=preserve_text, max_zoom=1.0,
            min_coverage_width=min_w, min_coverage_height=min_h,
            notes=["padding unavailable; forced to crop despite poor crop evidence"],
        )

    # --- Middle band: crop is not clearly worth it -> pad instead. ----------
    if necessity < crop_threshold:
        if allow_padding:
            return FramingDecision(
                action=FramingAction.PAD.value, confidence=0.62,
                crop_required=False, tracking_required=False, reason=reason,
                crop_necessity=necessity, selected_target_ids=selected_ids,
                preserve_text=preserve_text, max_zoom=1.0,
                min_coverage_width=min_w, min_coverage_height=min_h,
                notes=["marginal crop benefit; preserving full composition on a vertical canvas"],
            )
        return FramingDecision(
            action=FramingAction.STATIC_REFRAME.value, confidence=0.45,
            crop_required=True, tracking_required=False, reason=reason,
            crop_necessity=necessity, selected_target_ids=selected_ids,
            preserve_text=preserve_text, max_zoom=1.0,
            min_coverage_width=min_w, min_coverage_height=min_h,
            notes=["padding unavailable; falling back to a conservative static crop"],
        )

    # --- Crop is worth it. Static or dynamic? ------------------------------
    subject_motion = 0.0
    if subjects:
        subject_motion = max(
            (abs(t.velocity[0]) + abs(t.velocity[1]) * 0.6) for t in subjects
        )
    energy = max(float(motion_energy), subject_motion)
    # Moving the camera is itself a cost (it can read as nervous), so only
    # track when there is real movement to follow.
    tracking_required = energy > 0.012 and bool(subjects)
    action = (
        FramingAction.DYNAMIC_REFRAME.value if tracking_required
        else FramingAction.STATIC_REFRAME.value
    )
    desired_scale = 0.0
    if region is not None and region.w > 0:
        desired_scale = float(min(max_zoom, max(1.0, max_crop_width(source_ratio, target_ratio) / max(1e-6, region.w))))

    return FramingDecision(
        action=action, confidence=float(min(0.97, 0.55 + necessity * 0.45)),
        crop_required=True, tracking_required=tracking_required, reason=reason,
        crop_necessity=necessity, selected_target_ids=selected_ids,
        preserve_text=preserve_text, desired_subject_scale=desired_scale,
        max_zoom=max_zoom, min_coverage_width=min_w, min_coverage_height=min_h,
        notes=[f"motion energy {energy:.3f}"],
    )
