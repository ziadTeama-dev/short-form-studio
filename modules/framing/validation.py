"""Quality validation for a proposed framing.

The old pipeline accepted whatever ``optimize_crop`` returned. It computed a
local objective, took the argmax over a small grid, rate-limited the result,
and rendered it -- with no step that ever asked "is the thing we just
produced actually good?" A crop that sliced a face in half scored *slightly*
worse than one that didn't, and was still accepted if it happened to win.

This module makes failure explicit and inspectable. It reports **what** is
wrong (as structured issues with severities), not just a scalar, so the
caller can repair specific problems and so tests can assert on the actual
failure mode rather than on an opaque number moving in the right direction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .composition import composition_score
from .targets import PRESERVE_CATEGORIES, SUBJECT_CATEGORIES, TrackedTarget


class IssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"   # framing is unacceptable; must be repaired or rejected


@dataclass
class FramingIssue:
    code: str
    severity: str
    detail: str
    penalty: float = 0.0
    target_id: int | None = None


@dataclass
class ValidationReport:
    score: float
    issues: list[FramingIssue] = field(default_factory=list)
    coverage: float = 0.0
    composition: float = 0.0
    stability: float = 1.0

    @property
    def is_acceptable(self) -> bool:
        return not any(i.severity == IssueSeverity.CRITICAL.value for i in self.issues)

    def codes(self) -> list[str]:
        return [i.code for i in self.issues]


def _visible_fraction(
    bbox: tuple[float, float, float, float], crop: tuple[float, float, float, float]
) -> float:
    bx, by, bw, bh = bbox
    cx, cy, cw, ch = crop
    ix1, iy1 = max(bx, cx), max(by, cy)
    ix2, iy2 = min(bx + bw, cx + cw), min(by + bh, cy + ch)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return float((iw * ih) / max(1e-9, bw * bh))


def validate_framing(
    targets: list[TrackedTarget],
    crop: tuple[float, float, float, float],
    *,
    max_zoom: float = 1.18,
    scale: float = 1.0,
    min_face_visibility: float = 0.85,
    min_preserve_visibility: float = 0.60,
) -> ValidationReport:
    """Check a single crop rectangle against the content it's supposed to keep.

    ``crop`` and every target bbox are normalized source coordinates.
    """
    issues: list[FramingIssue] = []
    subjects = [t for t in targets if t.category in SUBJECT_CATEGORIES]
    preserve = [t for t in targets if t.category in PRESERVE_CATEGORIES]

    # --- Hard content failures -------------------------------------------
    for face in sorted(subjects, key=lambda t: t.importance, reverse=True)[:4]:
        visible = _visible_fraction(face.bbox, crop)
        if face.importance < 0.25:
            continue  # a weak, low-confidence detection isn't worth vetoing a crop
        if visible <= 0.05:
            issues.append(FramingIssue(
                "subject_lost", IssueSeverity.WARNING.value,
                f"subject {face.track_id} is entirely outside the crop",
                penalty=0.25, target_id=face.track_id,
            ))
        elif visible < min_face_visibility:
            # Partially clipped is worse than cleanly excluded: a half-face at
            # the frame edge looks like a mistake, an absent one looks like a
            # choice.
            severity = (
                IssueSeverity.CRITICAL.value if face.category == "face" and visible < 0.6
                else IssueSeverity.WARNING.value
            )
            issues.append(FramingIssue(
                "subject_clipped", severity,
                f"subject {face.track_id} only {visible:.0%} visible",
                penalty=0.35 * (1.0 - visible), target_id=face.track_id,
            ))

    for region in preserve:
        if region.importance < 0.3:
            continue
        visible = _visible_fraction(region.bbox, crop)
        if visible < min_preserve_visibility:
            issues.append(FramingIssue(
                "preserve_region_cropped", IssueSeverity.WARNING.value,
                f"{region.category} region only {visible:.0%} visible",
                penalty=0.30 * (1.0 - visible), target_id=region.track_id,
            ))

    # --- Geometry sanity --------------------------------------------------
    if scale > max_zoom + 1e-6:
        issues.append(FramingIssue(
            "excessive_zoom", IssueSeverity.WARNING.value,
            f"scale {scale:.3f} exceeds max zoom {max_zoom:.3f}",
            penalty=0.12,
        ))
    cx, cy, cw, ch = crop
    if cw <= 0 or ch <= 0 or cx < -1e-6 or cy < -1e-6 or cx + cw > 1.0 + 1e-6 or cy + ch > 1.0 + 1e-6:
        issues.append(FramingIssue(
            "invalid_crop", IssueSeverity.CRITICAL.value,
            "crop rectangle falls outside the source frame", penalty=1.0,
        ))

    # --- Coverage + composition ------------------------------------------
    weighted, total = 0.0, 0.0
    for target in targets:
        weight = max(0.05, target.importance)
        weighted += _visible_fraction(target.bbox, crop) * weight
        total += weight
    coverage = float(weighted / total) if total else 1.0
    comp = composition_score(targets, crop)

    penalty = sum(i.penalty for i in issues)
    score = float(max(0.0, min(1.0, 0.55 * coverage + 0.45 * comp - penalty)))
    return ValidationReport(score=score, issues=issues, coverage=coverage, composition=comp)


def validate_camera_path(
    path: list[tuple[float, float, float, float]],
    *,
    max_step: float = 0.075,
    max_zoom_step: float = 0.05,
    jitter_threshold: float = 0.004,
) -> ValidationReport:
    """Check a whole camera path for temporal problems.

    Catches the two failure modes that make AI reframing look obviously
    machine-made: sudden jumps, and constant tiny movement ("nervous camera")
    that serves no purpose. Both are invisible to any per-frame objective,
    which is why the old engine couldn't detect them.
    """
    issues: list[FramingIssue] = []
    if len(path) < 2:
        return ValidationReport(score=1.0, stability=1.0)

    jumps = 0
    jitter = 0
    total_motion = 0.0
    for (t0, x0, y0, s0), (t1, x1, y1, s1) in zip(path, path[1:]):
        dx, dy, ds = abs(x1 - x0), abs(y1 - y0), abs(s1 - s0)
        step = (dx * dx + dy * dy) ** 0.5
        total_motion += step
        if step > max_step or ds > max_zoom_step:
            jumps += 1
        elif 0.0 < step < jitter_threshold:
            jitter += 1

    if jumps:
        issues.append(FramingIssue(
            "camera_jump", IssueSeverity.WARNING.value,
            f"{jumps} abrupt camera movement(s)", penalty=min(0.4, 0.08 * jumps),
        ))
    jitter_ratio = jitter / max(1, len(path) - 1)
    if jitter_ratio > 0.5:
        issues.append(FramingIssue(
            "camera_jitter", IssueSeverity.WARNING.value,
            f"{jitter_ratio:.0%} of steps are sub-perceptual movement",
            penalty=0.15,
        ))

    mean_step = total_motion / max(1, len(path) - 1)
    stability = float(max(0.0, min(1.0, 1.0 - mean_step / max(1e-6, max_step))))
    penalty = sum(i.penalty for i in issues)
    return ValidationReport(
        score=float(max(0.0, min(1.0, stability - penalty))),
        issues=issues, stability=stability,
    )
