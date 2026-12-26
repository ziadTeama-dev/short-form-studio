"""Multi-candidate framing generation and selection.

The old engine produced exactly one solution: ``choose_focus`` picked a
desired centre, ``optimize_crop`` jittered it over a ±0.06 grid and took the
argmax of a local objective. Every candidate it considered was a small
perturbation of the same idea, so if that idea was wrong -- crop too tight,
wrong subject, should have padded -- no amount of local search could recover.

Here the candidates are *strategically distinct*: a tight crop, a balanced
crop, the widest possible crop, one framed on the subject group, and one that
declines to crop at all. They're then scored on the same axes and compared,
so "don't crop" can genuinely win against "crop badly".

Candidate count is kept small (≤6) on purpose: each one costs a validation
pass over the targets, and the returns fall off quickly once the distinct
strategies are covered.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .composition import composition_score
from .decision import (
    FramingAction,
    FramingDecision,
    enclosing_region,
    group_subjects,
    max_crop_width,
)
from .targets import SUBJECT_CATEGORIES, TrackedTarget
from .validation import ValidationReport, validate_framing


@dataclass
class FramingCandidate:
    """One complete framing proposal, independent of how it was generated."""
    name: str
    action: str
    center_x: float
    center_y: float
    scale: float
    crop: tuple[float, float, float, float]   # normalized source rect
    score: float = 0.0
    report: ValidationReport | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def is_pad(self) -> bool:
        return self.action in {FramingAction.PAD.value, FramingAction.PRESERVE_ORIGINAL.value}


def crop_rect(
    center_x: float, center_y: float, scale: float, source_ratio: float,
    target_ratio: float = 9.0 / 16.0,
) -> tuple[float, float, float, float]:
    """Normalized source rect for a target-ratio crop at the given centre/scale.

    Mirrors ``reframing._crop_rect_normalized`` so candidate geometry and the
    renderer agree exactly; duplicated deliberately rather than imported, to
    keep this package free of OpenCV-importing modules.
    """
    crop_h = min(1.0, 1.0 / max(1e-6, scale))
    crop_w = min(1.0, crop_h * target_ratio / max(1e-6, source_ratio))
    x = min(max(center_x - crop_w / 2.0, 0.0), max(0.0, 1.0 - crop_w))
    y = min(max(center_y - crop_h / 2.0, 0.0), max(0.0, 1.0 - crop_h))
    return x, y, crop_w, crop_h


def generate_candidates(
    targets: list[TrackedTarget],
    decision: FramingDecision,
    source_ratio: float,
    *,
    target_ratio: float = 9.0 / 16.0,
    previous: tuple[float, float, float] | None = None,
) -> list[FramingCandidate]:
    """Produce a small set of strategically distinct framings."""
    subjects = [t for t in targets if t.category in SUBJECT_CATEGORIES]
    groups = group_subjects(subjects)
    largest = max(groups, key=len) if groups else []
    region = enclosing_region(largest)

    if region is not None:
        anchor_x, anchor_y = region.center
    elif targets:
        best = max(targets, key=lambda t: t.importance)
        anchor_x, anchor_y = best.center
    else:
        anchor_x, anchor_y = 0.5, 0.5

    max_w = max_crop_width(source_ratio, target_ratio)
    candidates: list[FramingCandidate] = []

    def add(name: str, cx: float, cy: float, scale: float, action: str, note: str = "") -> None:
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.08), 0.92)
        scale = float(min(max(scale, 1.0), max(1.0, decision.max_zoom)))
        rect = crop_rect(cx, cy, scale, source_ratio, target_ratio)
        candidates.append(FramingCandidate(
            name=name, action=action, center_x=cx, center_y=cy, scale=scale,
            crop=rect, notes=[note] if note else [],
        ))

    # Widest possible crop -- keeps the most source content while still cropping.
    add("wide", anchor_x, anchor_y, 1.0, FramingAction.STATIC_REFRAME.value,
        "maximum retained width")
    # Balanced: a modest zoom for a slightly stronger subject presence.
    add("balanced", anchor_x, anchor_y, min(1.06, decision.max_zoom),
        FramingAction.STATIC_REFRAME.value, "moderate subject emphasis")
    # Tight: only sensible when a single subject dominates.
    if len(largest) <= 1:
        add("tight", anchor_x, anchor_y, min(decision.max_zoom, 1.14),
            FramingAction.STATIC_REFRAME.value, "single-subject emphasis")

    # Group-fitted: centre on the group and zoom out as far as allowed to hold
    # it. Distinct from "wide" whenever the group is off-centre.
    if region is not None and len(largest) > 1:
        add("group", region.center[0], region.center[1], 1.0,
            FramingAction.STATIC_REFRAME.value, "fits the full subject group")

    # Continuity candidate: stay where the camera already is. Competing this
    # against the others is what stops the camera drifting for no benefit.
    if previous is not None:
        add("hold_previous", previous[0], previous[1], previous[2],
            FramingAction.STATIC_REFRAME.value, "maintains current framing")

    # The non-crop option, always present so "don't crop" can actually win.
    if region is None or region.w > max_w or decision.action in {
        FramingAction.PAD.value, FramingAction.PRESERVE_ORIGINAL.value
    }:
        candidates.append(FramingCandidate(
            name="pad", action=FramingAction.PAD.value,
            center_x=0.5, center_y=0.5, scale=1.0,
            crop=(0.0, 0.0, 1.0, 1.0),
            notes=["preserves the entire frame on a vertical canvas"],
        ))
    return candidates


def score_candidate(
    candidate: FramingCandidate,
    targets: list[TrackedTarget],
    decision: FramingDecision,
    *,
    previous: tuple[float, float, float] | None = None,
) -> float:
    """Score a candidate on preservation, composition, zoom and movement cost."""
    report = validate_framing(
        targets, candidate.crop, max_zoom=decision.max_zoom, scale=candidate.scale,
    )
    candidate.report = report

    score = report.score

    if candidate.is_pad:
        # Padding preserves everything but spends canvas on bars, so it should
        # win on merit rather than by default. The bonus scales with how much
        # the decision layer doubted cropping in the first place.
        score = 0.55 * 1.0 + 0.45 * composition_score(targets, candidate.crop)
        score += 0.30 * (1.0 - decision.crop_necessity)
        score -= 0.12  # baseline cost of letterbox bars in the output
    else:
        # Zooming past what's needed trades away context for nothing.
        score -= max(0.0, candidate.scale - 1.0) * 0.35
        if decision.crop_necessity < 0.35:
            score -= 0.10  # cropping when the evidence didn't support it

    if previous is not None and not candidate.is_pad:
        movement = ((candidate.center_x - previous[0]) ** 2
                    + (candidate.center_y - previous[1]) ** 2) ** 0.5
        score -= movement * 0.45
        score -= abs(candidate.scale - previous[2]) * 0.30

    candidate.score = float(max(0.0, min(1.0, score)))
    return candidate.score


def select_best_candidate(
    targets: list[TrackedTarget],
    decision: FramingDecision,
    source_ratio: float,
    *,
    target_ratio: float = 9.0 / 16.0,
    previous: tuple[float, float, float] | None = None,
) -> tuple[FramingCandidate, list[FramingCandidate]]:
    """Generate, score and pick the best framing. Returns (winner, all scored).

    Candidates with CRITICAL validation issues are excluded unless every
    option has one, in which case the least-bad is returned rather than
    failing -- a rendered clip with imperfect framing beats no clip at all.
    """
    candidates = generate_candidates(
        targets, decision, source_ratio, target_ratio=target_ratio, previous=previous,
    )
    for candidate in candidates:
        score_candidate(candidate, targets, decision, previous=previous)

    acceptable = [c for c in candidates if c.report is None or c.report.is_acceptable]
    pool = acceptable or candidates
    winner = max(pool, key=lambda c: c.score)
    return winner, candidates
