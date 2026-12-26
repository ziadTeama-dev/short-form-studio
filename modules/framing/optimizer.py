"""Bounded repair / re-optimization loop.

Candidate generation and validation already existed; what was missing was the
feedback edge between them. The engine selected the best *first-pass*
candidate and rendered it, even when every candidate in that pass had the same
fixable flaw -- because all of them were generated from the same constraints.

This closes the loop: read the structured violations from the winner, derive a
*different set of constraints* that specifically addresses them, and generate
a fresh round. Each repair is targeted, not a random re-roll:

    subject_clipped          -> re-centre on the clipped subject, widen
    preserve_region_cropped  -> widen, or stop cropping altogether
    excessive_zoom           -> lower the zoom ceiling
    subject_lost             -> widen to bring the lost subject back

Iterations are hard-bounded (``max_iterations``) and the loop exits as soon as
a candidate validates cleanly, so a pathological shot costs a small constant
amount of extra work rather than spinning.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .candidates import FramingCandidate, crop_rect, score_candidate
from .decision import FramingAction, FramingDecision
from .targets import SUBJECT_CATEGORIES, TrackedTarget
from .validation import validate_framing


@dataclass
class RepairAttempt:
    """One iteration of the loop, recorded so the process is inspectable."""
    iteration: int
    candidate_name: str
    score: float
    violations: list[str] = field(default_factory=list)
    adjustment: str = ""


@dataclass
class OptimizationResult:
    winner: FramingCandidate
    iterations: int
    attempts: list[RepairAttempt] = field(default_factory=list)
    repaired: bool = False
    final_violations: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not self.final_violations


def _repair_candidates(
    violations: list[str],
    targets: list[TrackedTarget],
    decision: FramingDecision,
    source_ratio: float,
    winner: FramingCandidate,
    *,
    target_ratio: float,
    iteration: int,
) -> tuple[list[FramingCandidate], str]:
    """Build candidates that specifically address the observed violations."""
    repairs: list[FramingCandidate] = []
    notes: list[str] = []
    subjects = [t for t in targets if t.category in SUBJECT_CATEGORIES]

    def add(name: str, cx: float, cy: float, scale: float, note: str) -> None:
        cx = float(min(max(cx, 0.0), 1.0))
        cy = float(min(max(cy, 0.08), 0.92))
        scale = float(min(max(scale, 1.0), max(1.0, decision.max_zoom)))
        repairs.append(FramingCandidate(
            name=f"{name}_r{iteration}", action=FramingAction.STATIC_REFRAME.value,
            center_x=cx, center_y=cy, scale=scale,
            crop=crop_rect(cx, cy, scale, source_ratio, target_ratio), notes=[note],
        ))

    if "excessive_zoom" in violations:
        add("zoom_out", winner.center_x, winner.center_y, 1.0, "zoom reduced to minimum")
        notes.append("lowered zoom ceiling")

    if "subject_clipped" in violations or "subject_lost" in violations:
        # Re-centre on the subject that was being cut, at the widest zoom.
        affected = [
            t for t in subjects
            if _visible(t, winner.crop) < 0.85 and t.importance >= 0.25
        ]
        if affected:
            worst = min(affected, key=lambda t: _visible(t, winner.crop))
            add("recenter", worst.center[0], worst.center[1], 1.0,
                f"re-centred on clipped subject {worst.track_id}")
            notes.append("re-centred on the clipped subject")
            # Also try splitting the difference with the current framing, in
            # case both the incumbent and the clipped subject can be held.
            add("compromise", (winner.center_x + worst.center[0]) / 2.0,
                (winner.center_y + worst.center[1]) / 2.0, 1.0,
                "compromise between current framing and clipped subject")

    if "preserve_region_cropped" in violations:
        preserve = [t for t in targets if t.is_preserve_region() and t.importance >= 0.3]
        if preserve:
            biggest = max(preserve, key=lambda t: t.bbox[2] * t.bbox[3])
            add("on_preserve", biggest.center[0], biggest.center[1], 1.0,
                "framed on the endangered text/screen region")
            notes.append("re-framed onto the preserve region")

    # Whatever the violation, "stop cropping" is always a legitimate repair --
    # and for several of these it is the only one that fully resolves the
    # problem, so it must be in the pool rather than assumed inferior.
    repairs.append(FramingCandidate(
        name=f"pad_r{iteration}", action=FramingAction.PAD.value,
        center_x=0.5, center_y=0.5, scale=1.0, crop=(0.0, 0.0, 1.0, 1.0),
        notes=["repair: preserve the full frame instead of cropping"],
    ))
    notes.append("offered a non-crop alternative")
    return repairs, "; ".join(notes)


def _visible(target: TrackedTarget, crop: tuple[float, float, float, float]) -> float:
    bx, by, bw, bh = target.bbox
    cx, cy, cw, ch = crop
    ix1, iy1 = max(bx, cx), max(by, cy)
    ix2, iy2 = min(bx + bw, cx + cw), min(by + bh, cy + ch)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return float((iw * ih) / max(1e-9, bw * bh))


def optimize_framing(
    targets: list[TrackedTarget],
    decision: FramingDecision,
    source_ratio: float,
    initial_candidates: list[FramingCandidate],
    *,
    target_ratio: float = 9.0 / 16.0,
    previous: tuple[float, float, float] | None = None,
    max_iterations: int = 3,
) -> OptimizationResult:
    """Validate, repair and re-validate until clean or out of iterations.

    Returns the best candidate found across *all* rounds -- a repair round is
    not automatically trusted over the original, it has to actually score
    better.
    """
    pool = list(initial_candidates)
    attempts: list[RepairAttempt] = []
    best: FramingCandidate | None = None
    best_violations: list[str] = []
    repaired = False

    for iteration in range(max(1, int(max_iterations))):
        for candidate in pool:
            if candidate.report is None:
                if candidate.is_pad:
                    score_candidate(candidate, targets, decision, previous=previous)
                    candidate.report = validate_framing(
                        targets, candidate.crop, max_zoom=decision.max_zoom,
                        scale=candidate.scale,
                    )
                else:
                    score_candidate(candidate, targets, decision, previous=previous)

        acceptable = [c for c in pool if c.report is None or c.report.is_acceptable]
        round_winner = max(acceptable or pool, key=lambda c: c.score)
        violations = round_winner.report.codes() if round_winner.report else []

        attempts.append(RepairAttempt(
            iteration=iteration, candidate_name=round_winner.name,
            score=round_winner.score, violations=list(violations),
        ))

        if best is None or round_winner.score > best.score:
            best, best_violations = round_winner, list(violations)

        if not violations:
            break  # clean result; nothing to repair

        if iteration == max_iterations - 1:
            break  # bounded: stop rather than keep trying

        repairs, adjustment = _repair_candidates(
            violations, targets, decision, source_ratio, round_winner,
            target_ratio=target_ratio, iteration=iteration + 1,
        )
        if not repairs:
            break
        attempts[-1].adjustment = adjustment
        repaired = True
        pool = repairs

    assert best is not None
    return OptimizationResult(
        winner=best, iterations=len(attempts), attempts=attempts,
        repaired=repaired, final_violations=best_violations,
    )
