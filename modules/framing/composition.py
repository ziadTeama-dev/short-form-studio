"""Composition quality scoring.

The previous engine treated any geometrically valid 9:16 rectangle as an
acceptable crop. A crop that puts a face flush against the top edge, or
centres a subject who is walking rapidly out of frame, is "valid" and was
therefore accepted.

These are **soft preferences**, deliberately. Every function returns a score
in [0, 1] that the candidate scorer weighs against content preservation --
none of them can veto a candidate on their own. Hard safety (a face actually
being cut in half, subtitle regions being destroyed) belongs in
``validation.py``, not here: composition taste must never outrank keeping the
subject in frame.
"""
from __future__ import annotations

from .targets import SUBJECT_CATEGORIES, TrackedTarget

# Vertical band where burned-in captions typically sit, as a fraction of the
# *output* frame. Mirrors REFRAME_CAPTION_TOP/BOTTOM in config so composition
# and the existing caption penalty agree about where text lives.
CAPTION_BAND_TOP = 0.70
CAPTION_BAND_BOTTOM = 0.94


def _to_crop_space(
    bbox: tuple[float, float, float, float],
    crop: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Express a source-normalized bbox in crop-relative (output) coordinates."""
    cx, cy, cw, ch = crop
    x, y, w, h = bbox
    return ((x - cx) / max(1e-6, cw), (y - cy) / max(1e-6, ch),
            w / max(1e-6, cw), h / max(1e-6, ch))


def headroom_score(
    subject: TrackedTarget, crop: tuple[float, float, float, float]
) -> float:
    """Reward a natural gap above the subject's head.

    Too little reads as cramped/decapitated; too much leaves the subject
    stranded at the bottom of frame. The ideal band (~6–18% of frame height
    above the head) is standard portrait framing practice.
    """
    x, y, w, h = _to_crop_space(subject.bbox, crop)
    if h <= 0:
        return 0.0
    headroom = y  # gap from top of output frame to top of subject box
    if headroom < 0:
        return 0.0                      # head is cut off by the top edge
    if 0.06 <= headroom <= 0.18:
        return 1.0
    if headroom < 0.06:
        return float(max(0.0, headroom / 0.06)) * 0.8
    return float(max(0.0, 1.0 - (headroom - 0.18) / 0.45))


def lead_room_score(
    subject: TrackedTarget, crop: tuple[float, float, float, float]
) -> float:
    """Reward space *ahead* of a moving subject rather than behind them.

    A subject moving right should sit left of centre so the viewer can see
    where they're going. Returns a neutral 0.5 when the subject isn't moving
    meaningfully -- absence of motion is not a composition failure.
    """
    vx = subject.velocity[0]
    if abs(vx) < 0.004:
        return 0.5
    x, y, w, h = _to_crop_space(subject.bbox, crop)
    center_x = x + w / 2.0
    if not (0.0 <= center_x <= 1.0):
        return 0.0
    # Positive when the subject sits on the opposite side from their heading.
    offset = center_x - 0.5
    alignment = -offset * (1.0 if vx > 0 else -1.0)
    return float(max(0.0, min(1.0, 0.5 + alignment * 2.2)))


def thirds_score(
    subject: TrackedTarget, crop: tuple[float, float, float, float]
) -> float:
    """Reward placing the subject near a rule-of-thirds line (or centre).

    Centre is treated as an equally valid choice, not a failure: for a single
    talking head, dead centre is the conventional and correct composition.
    """
    x, y, w, h = _to_crop_space(subject.bbox, crop)
    cx = x + w / 2.0
    if not (0.0 <= cx <= 1.0):
        return 0.0
    best = min(abs(cx - anchor) for anchor in (1 / 3, 0.5, 2 / 3))
    return float(max(0.0, 1.0 - best / 0.22))


def subject_scale_score(
    subject: TrackedTarget, crop: tuple[float, float, float, float]
) -> float:
    """Reward a subject occupying a comfortable share of the output frame."""
    x, y, w, h = _to_crop_space(subject.bbox, crop)
    area = max(0.0, w) * max(0.0, h)
    if area <= 0:
        return 0.0
    if 0.06 <= area <= 0.40:
        return 1.0
    if area < 0.06:
        return float(area / 0.06)
    return float(max(0.0, 1.0 - (area - 0.40) / 0.45))


def caption_safety_score(
    targets: list[TrackedTarget], crop: tuple[float, float, float, float]
) -> float:
    """Penalize putting a face where burned-in captions will cover it."""
    faces = [t for t in targets if t.category in SUBJECT_CATEGORIES]
    if not faces:
        return 1.0
    worst = 1.0
    for face in faces:
        x, y, w, h = _to_crop_space(face.bbox, crop)
        cy = y + h / 2.0
        if 0.0 <= x + w / 2.0 <= 1.0 and CAPTION_BAND_TOP <= cy <= CAPTION_BAND_BOTTOM:
            worst = min(worst, 0.35)
    return worst


def composition_score(
    targets: list[TrackedTarget],
    crop: tuple[float, float, float, float],
    *,
    primary: TrackedTarget | None = None,
) -> float:
    """Aggregate soft-composition quality in [0, 1] for a candidate crop.

    Returns a neutral 0.5 when there's no subject to compose around -- for
    gameplay, screen recordings or abstract b-roll, portrait-composition
    rules simply don't apply, and scoring such a shot as "badly composed"
    would push the engine toward meaningless reframing.
    """
    subjects = [t for t in targets if t.category in SUBJECT_CATEGORIES]
    if primary is None:
        primary = max(subjects, key=lambda t: t.importance, default=None)
    if primary is None:
        return 0.5
    return float(
        0.30 * headroom_score(primary, crop)
        + 0.20 * thirds_score(primary, crop)
        + 0.20 * subject_scale_score(primary, crop)
        + 0.15 * lead_room_score(primary, crop)
        + 0.15 * caption_safety_score(targets, crop)
    )
