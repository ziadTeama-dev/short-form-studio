"""Content-aware 9:16 reframing planner.

The module is intentionally lightweight: OpenCV perception + deterministic
optimization, with optional model hooks.  It upgrades face-following into a
shared perception/importance/composition pipeline while remaining CPU-safe.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

import cv2
import numpy as np

from .subject_detection import detect_faces, detect_people

from config import (
    TRACKING_MIN_X, TRACKING_MAX_X,
    REFRAME_MIN_SCALE, REFRAME_MAX_SCALE,
    REFRAME_MAX_CROP_SPEED, REFRAME_MAX_ZOOM_SPEED,
    REFRAME_PREDICTION_HORIZON, REFRAME_TARGET_SWITCH_THRESHOLD,
    REFRAME_MIN_TARGET_HOLD, REFRAME_CAPTION_TOP, REFRAME_CAPTION_BOTTOM,
    REFRAME_DETECTION_INTERVAL, REFRAME_OPTIMIZATION_SAMPLES,
)


class ReframeMode(str, Enum):
    AUTO = "auto"
    TALKING_HEAD = "talking_head"
    TWO_PERSON = "two_person"
    GROUP = "group"
    REACTION = "reaction"
    GAMING = "gaming"
    SPORTS = "sports"
    SCREEN = "screen"
    PRESENTATION = "presentation"
    TUTORIAL = "tutorial"
    ACTION = "action"
    STORY = "story"
    ANIMATION = "animation"
    UNKNOWN = "unknown"


@dataclass
class VisualTarget:
    target_id: int
    category: str
    bbox: tuple[int, int, int, int]
    confidence: float = 0.5
    importance: float = 0.5
    velocity: tuple[float, float] = (0.0, 0.0)
    direction: tuple[float, float] = (0.0, 0.0)
    persistence: float = 0.0
    source: str = "vision"
    semantic_score: float = 0.0
    action_score: float = 0.0
    speaker_score: float = 0.0
    text_score: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, y + h / 2.0

    @property
    def area_ratio(self) -> float:
        return max(0.0, float(self.bbox[2] * self.bbox[3]))


@dataclass
class CameraState:
    center_x: float = 0.5
    center_y: float = 0.5
    scale: float = 1.0


@dataclass
class FocusEvent:
    timestamp: float
    event: str
    previous_category: str | None = None
    current_category: str | None = None
    confidence: float = 0.0
    reason: str = ""


@dataclass
class ReframingPolicy:
    mode: str
    confidence: float
    weights: dict[str, float] = field(default_factory=dict)
    preferred_scale: float = 1.0
    max_scale: float = 1.0
    prediction_horizon: float = REFRAME_PREDICTION_HORIZON
    responsive: float = 0.25
    preserve_wide: bool = False


def classify_content(
    content_type: str | None,
    face_counts: Iterable[int] = (),
    screen_scores: Iterable[float] = (),
    motion_scores: Iterable[float] = (),
) -> tuple[str, float]:
    requested = str(content_type or "auto").strip().lower()
    aliases = {
        "podcast": ReframeMode.TALKING_HEAD.value,
        "interview": ReframeMode.TWO_PERSON.value,
        "multi_speaker": ReframeMode.GROUP.value,
        "street_interview": ReframeMode.TWO_PERSON.value,
        "movies_commentary": ReframeMode.STORY.value,
        "documentary": ReframeMode.STORY.value,
        "lecture": ReframeMode.PRESENTATION.value,
        "technology": ReframeMode.TUTORIAL.value,
        # Broadened to cover more of modules.content_types.CONTENT_TYPES.
        # Left deliberately unmapped where the label doesn't reliably imply a
        # single composition (e.g. "comedy", "finance", "lifestyle" can be
        # talking-head, a sketch, or b-roll) -- those still get a real
        # frame-based classification from the heuristics below instead of a
        # guessed mapping that could be wrong as often as it's right.
        "business": ReframeMode.TALKING_HEAD.value,
        "entrepreneurship": ReframeMode.TALKING_HEAD.value,
        "news": ReframeMode.TALKING_HEAD.value,
        "motivation": ReframeMode.TALKING_HEAD.value,
        "storytelling": ReframeMode.STORY.value,
        "drama": ReframeMode.STORY.value,
        "speech": ReframeMode.PRESENTATION.value,
        "cartoon": ReframeMode.ANIMATION.value,
        "anime": ReframeMode.ANIMATION.value,
    }
    if requested in aliases:
        requested = aliases[requested]
    supported = {m.value for m in ReframeMode}
    if requested in supported and requested != "auto":
        return requested, 0.93

    faces = list(face_counts)
    screens = list(screen_scores)
    motion = list(motion_scores)
    avg_faces = float(np.mean(faces)) if faces else 0.0
    screen = float(np.percentile(screens, 75)) if screens else 0.0
    mv = float(np.median(motion)) if motion else 0.0
    if screen > 0.62:
        return ReframeMode.SCREEN.value, min(0.82, 0.58 + screen * 0.35)
    if avg_faces >= 3:
        return ReframeMode.GROUP.value, 0.78
    if avg_faces >= 2:
        return ReframeMode.TWO_PERSON.value, 0.74
    if mv > 0.55:
        return ReframeMode.ACTION.value, 0.66
    if avg_faces >= 1:
        return ReframeMode.TALKING_HEAD.value, 0.65
    return ReframeMode.UNKNOWN.value, 0.40


def policy_for_mode(mode: str, confidence: float = 0.5) -> ReframingPolicy:
    m = str(mode or "unknown").lower()
    common = {
        "face": 0.45, "person": 0.35, "object": 0.30, "motion": 0.25,
        "screen": 0.35, "text": 0.25, "action": 0.30,
        "composition": 0.30, "center": 0.10, "salient": 0.30,
    }
    if m == ReframeMode.TALKING_HEAD.value:
        return ReframingPolicy(m, confidence, {**common, "face": .72, "speaker": .20, "motion": .10}, 1.08, 1.14, responsive=.18)
    if m == ReframeMode.TWO_PERSON.value:
        return ReframingPolicy(m, confidence, {**common, "face": .62, "speaker": .18, "composition": .55}, 1.00, 1.05, responsive=.30, preserve_wide=True)
    if m == ReframeMode.GROUP.value:
        return ReframingPolicy(m, confidence, {**common, "face": .58, "composition": .65, "motion": .18}, 1.00, 1.02, responsive=.24, preserve_wide=True)
    if m == ReframeMode.REACTION.value:
        return ReframingPolicy(m, confidence, {**common, "face": .60, "motion": .42, "action": .38}, 1.08, 1.18, responsive=.38)
    if m == ReframeMode.GAMING.value:
        # face raised from a prior .18: gaming content very often pairs
        # gameplay with a reaction facecam (IShowSpeed/KSI-style), where the
        # face is a large part of the draw, not just an accessory to the
        # screen -- see detect_facecam_region() for the complementary
        # position-based boost that identifies that specific facecam.
        return ReframingPolicy(m, confidence, {**common, "screen": .95, "text": .65, "motion": .80, "action": .85, "face": .28, "salient": .20}, 1.00, 1.03, responsive=.52, preserve_wide=True)
    if m == ReframeMode.SPORTS.value:
        return ReframingPolicy(m, confidence, {**common, "person": .62, "object": .92, "motion": .95, "action": .90, "face": .18}, 1.00, 1.06, responsive=.68, preserve_wide=True)
    if m in {ReframeMode.SCREEN.value, ReframeMode.PRESENTATION.value, ReframeMode.TUTORIAL.value}:
        return ReframingPolicy(m, confidence, {**common, "screen": .96, "text": .92, "face": .12, "composition": .75}, 1.00, 1.02, responsive=.34, preserve_wide=True)
    if m == ReframeMode.ACTION.value:
        return ReframingPolicy(m, confidence, {**common, "motion": .95, "action": .92, "object": .72, "face": .20, "salient": .40}, 1.00, 1.05, responsive=.72, preserve_wide=True)
    if m == ReframeMode.STORY.value:
        return ReframingPolicy(m, confidence, {**common, "face": .50, "object": .55, "composition": .65, "motion": .40, "salient": .45}, 1.00, 1.08, responsive=.28)
    if m == ReframeMode.ANIMATION.value:
        # No trained cascade here reliably detects cartoon/anime faces, so
        # this leans on the content-agnostic saliency detector plus motion
        # instead of face weight. preserve_wide keeps more of the frame so a
        # character isn't clipped when saliency's bounding box is a rough
        # approximation rather than a precise face/body box.
        return ReframingPolicy(m, confidence, {**common, "salient": .70, "object": .55, "motion": .45, "face": .25, "composition": .55}, 1.00, 1.06, responsive=.36, preserve_wide=True)
    return ReframingPolicy(ReframeMode.UNKNOWN.value, confidence, {**common, "salient": .55}, 1.00, 1.08, responsive=.22)


def detect_facecam_region(
    per_frame_faces: list[list[tuple[float, float]]],
    corner_margin: float = 0.32,
    min_presence_fraction: float = 0.35,
    max_position_std: float = 0.06,
) -> tuple[float, float] | None:
    """Detect a persistent corner-positioned face across a clip's sampled
    frames -- i.e. a webcam/facecam overlay, the format IShowSpeed/KSI-style
    gaming-reaction content is built around (gameplay or another feed in the
    background, a small reaction facecam fixed in one corner). A real camera
    following a moving subject produces face positions that drift frame to
    frame; a facecam overlay barely moves at all, so a tight position
    cluster confined to a screen corner is a strong, distinctive signal.

    `per_frame_faces`: for each sampled frame, the list of normalized
    (cx, cy) centers of every detected face. Pure function -- no video/frame
    access -- so it's directly unit-testable against synthetic coordinates.

    Returns the (cx, cy) of the facecam region if found, else None. This is
    a single-cluster heuristic, not general clustering: a video with two
    distinct persistent corner faces (e.g. two separate webcam overlays)
    will average across both and likely fail the std-dev check, correctly
    returning None rather than a misleading midpoint.
    """
    def in_corner(cx: float, cy: float) -> bool:
        return (cx < corner_margin or cx > 1 - corner_margin) and (cy < corner_margin or cy > 1 - corner_margin)

    total_frames = len(per_frame_faces)
    if total_frames == 0:
        return None
    corner_points = [(cx, cy) for frame_faces in per_frame_faces for cx, cy in frame_faces if in_corner(cx, cy)]
    if not corner_points or len(corner_points) / total_frames < min_presence_fraction:
        return None
    xs = [p[0] for p in corner_points]
    ys = [p[1] for p in corner_points]
    if max(float(np.std(xs)), float(np.std(ys))) > max_position_std:
        return None
    return float(np.mean(xs)), float(np.mean(ys))


_SALIENCY_DETECTOR: Any = None
_SALIENCY_UNAVAILABLE = False


class _SpectralResidualSaliencyFallback:
    """Small OpenCV-core/NumPy implementation for non-contrib installations.

    It follows the spectral-residual saliency recipe (log amplitude minus a
    local average, inverse DFT, then Gaussian smoothing). It deliberately
    implements the same ``computeSaliency`` interface as OpenCV contrib so
    the consumer can stay identical across environments.
    """

    def computeSaliency(self, image: np.ndarray) -> tuple[bool, np.ndarray]:  # noqa: N802 - OpenCV API shape
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
            gray = gray.astype(np.float32, copy=False)
            if gray.size == 0 or float(np.std(gray)) < 1e-6:
                return False, np.zeros(gray.shape, dtype=np.float32)
            spectrum = cv2.dft(gray, flags=cv2.DFT_COMPLEX_OUTPUT)
            planes = cv2.split(spectrum)
            real, imag = planes[0], planes[1]
            amplitude = cv2.magnitude(real, imag)
            log_amplitude = np.log(np.maximum(amplitude, 1e-8))
            average = cv2.blur(log_amplitude, (3, 3))
            residual = log_amplitude - average
            phase = cv2.phase(real, imag, angleInDegrees=False)
            complex_real = np.exp(residual) * np.cos(phase)
            complex_imag = np.exp(residual) * np.sin(phase)
            reconstructed = cv2.merge([complex_real, complex_imag]).astype(np.float32)
            spatial = cv2.idft(reconstructed, flags=cv2.DFT_SCALE | cv2.DFT_COMPLEX_OUTPUT)
            saliency = cv2.magnitude(*cv2.split(spatial))
            saliency = cv2.GaussianBlur(saliency, (9, 9), 2.5)
            maximum = float(np.max(saliency)) if saliency.size else 0.0
            minimum = float(np.min(saliency)) if saliency.size else 0.0
            if maximum - minimum < 1e-8:
                return False, np.zeros(gray.shape, dtype=np.float32)
            normalized = (saliency - minimum) / (maximum - minimum)
            return True, normalized.astype(np.float32)
        except Exception:
            # Detection is opportunistic. The calling path already knows how
            # to continue with face/body/text/motion targets alone.
            return False, np.zeros(image.shape[:2], dtype=np.float32)


def _get_saliency_detector():
    global _SALIENCY_DETECTOR, _SALIENCY_UNAVAILABLE
    if _SALIENCY_UNAVAILABLE:
        return None
    if _SALIENCY_DETECTOR is None:
        try:
            saliency_module = getattr(cv2, "saliency", None)
            factory = getattr(saliency_module, "StaticSaliencySpectralResidual_create", None)
            _SALIENCY_DETECTOR = factory() if callable(factory) else _SpectralResidualSaliencyFallback()
        except Exception:
            try:
                _SALIENCY_DETECTOR = _SpectralResidualSaliencyFallback()
            except Exception:  # pragma: no cover - defensive for broken OpenCV builds
                _SALIENCY_UNAVAILABLE = True
                return None
    return _SALIENCY_DETECTOR


def _saliency_targets(frame: np.ndarray, offset: int = 4000, max_targets: int = 2) -> list[VisualTarget]:
    """Generic, content-agnostic "what looks visually important here" detector.

    Unlike face/person/screen detection, this makes no assumption about WHAT
    the subject is: spectral-residual saliency is a frequency-domain
    contrast measure, so it works on content none of the trained cascades
    cover -- cartoons, anime, motion graphics, objects, wildlife, abstract
    visuals. Used only as a fallback (see perceive()) when no face or person
    was found, since a real face/person detection is more precise whenever
    an actual one is on screen; this exists specifically for the content
    that leaves those detectors with nothing to find.
    """
    detector = _get_saliency_detector()
    if detector is None:
        return []
    fh, fw = frame.shape[:2]
    small = cv2.resize(frame, (192, 108)) if fw > 192 else frame
    try:
        success, saliency_map = detector.computeSaliency(small)
    except Exception:
        return []
    if not success or saliency_map is None:
        return []
    saliency_map = np.clip(np.asarray(saliency_map, dtype=np.float32), 0, 1)
    # A flat/textureless frame makes spectral-residual saliency degenerate:
    # with no real frequency content to compute a residual against, the map
    # collapses to ~uniform (near 1.0 almost everywhere in practice) instead
    # of naturally low. A near-zero standard deviation is the signature of
    # that degenerate case; the tiny high end that remains is FFT
    # boundary/precision artifacts concentrated at the frame's corners, not
    # a real salient region, so this is treated as "nothing salient here"
    # rather than trusting the top of a meaningless, essentially flat map.
    if float(np.std(saliency_map)) < 0.02:
        return []
    threshold = max(0.35, float(np.mean(saliency_map) + 1.4 * np.std(saliency_map)))
    mask = np.uint8(saliency_map >= threshold) * 255
    # Spectral-residual saliency responds to edges/boundaries (frequency-domain
    # contrast), not filled interiors -- a single solid high-contrast object
    # typically shows up as several disconnected fragments around its edges
    # rather than one filled blob. A wide dilate merges nearby fragments back
    # into the one cohesive region they actually belong to; MORPH_CLOSE alone
    # (a much smaller structuring element) was not enough to bridge the gaps.
    mask = cv2.dilate(mask, np.ones((13, 13), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    sh, sw = small.shape[:2]
    scale_x, scale_y = fw / sw, fh / sh
    out: list[VisualTarget] = []
    for i, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:max_targets]):
        x, y, bw, bh = cv2.boundingRect(c)
        area = (bw * bh) / max(1.0, sw * sh)
        if area < 0.015 or area > 0.85:
            continue
        roi = saliency_map[y:y + bh, x:x + bw]
        strength = float(np.clip(np.mean(roi), 0, 1)) if roi.size else 0.0
        bbox = (int(x * scale_x), int(y * scale_y), int(bw * scale_x), int(bh * scale_y))
        conf = float(np.clip(0.35 + strength * 0.5, 0.30, 0.80))
        out.append(VisualTarget(offset + i, "salient", bbox, conf, conf, source="saliency", semantic_score=strength))
    return out


def perceive(frame: np.ndarray, prev: np.ndarray | None, face_cascade=None) -> list[VisualTarget]:
    h, w = frame.shape[:2]
    targets: list[VisualTarget] = []
    faces = detect_faces(frame)
    for i, box in enumerate(faces):
        area = (box[2] * box[3]) / max(1.0, w*h)
        conf = float(np.clip(.45 + area * 12.0, .35, .98))
        targets.append(VisualTarget(i, "face", box, conf, conf, source="face"))
    # Body fallback only when faces are sparse: catches a subject turned away,
    # too small/distant for the face cascades, or otherwise off-angle -- the
    # same situations that make purely face-based reframing miss content.
    people: list[tuple[int, int, int, int]] = []
    if len(faces) < 2:
        people = detect_people(frame)
        for j, pbox in enumerate(people):
            px, py, pw, ph = pbox
            pcx, pcy = px + pw / 2, py + ph / 2
            overlaps_face = any(
                abs(pcx - (fx + fw / 2)) < 0.35 * max(pw, fw) and abs(pcy - (fy + fh / 2)) < 0.35 * max(ph, fh)
                for fx, fy, fw, fh in faces
            )
            if overlaps_face:
                continue
            area = (pw * ph) / max(1.0, w * h)
            conf = float(np.clip(.30 + area * 8.0, .25, .70))
            targets.append(VisualTarget(2000 + j, "person", pbox, conf, conf, source="person"))
    # Generic saliency fallback: only when nothing face/person-like anchors
    # the frame, so it never overrides a real face/person detection -- it
    # exists specifically for content those detectors don't cover at all.
    if len(faces) == 0 and len(people) == 0:
        targets.extend(_saliency_targets(frame))
    targets.extend(_screen_and_text_targets(frame))
    targets.extend(_motion_targets(frame, prev))
    return targets


def _screen_and_text_targets(frame: np.ndarray) -> list[VisualTarget]:
    """Lightweight screen/text region approximation; avoids OCR/model dependency."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 80, 160)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    targets: list[VisualTarget] = []
    tid = 1000
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = (bw * bh) / max(1.0, w * h)
        aspect = bw / max(1.0, bh)
        if area < 0.12 or bw < 180 or bh < 90:
            continue
        rect_score = min(1.0, area * 3.0) * (1.0 if 1.2 <= aspect <= 3.3 else .55)
        roi = edges[y:y+bh, x:x+bw]
        density = float(np.mean(roi > 0)) if roi.size else 0.0
        targets.append(VisualTarget(tid, "screen", (x, y, bw, bh), rect_score, rect_score, source="screen", text_score=min(1.0, density * 4.0)))
        tid += 1
        if len(targets) >= 3:
            break

    # Text/UI heuristic: small dense connected components aggregated into bands.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    bands = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(bands, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:16]:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 80 or bh < 10 or bh > h * .25:
            continue
        density = float(np.mean(edges[max(0,y):min(h,y+bh), max(0,x):min(w,x+bw)] > 0))
        if density < 0.03:
            continue
        score = float(np.clip(density * 2.5, 0.15, 0.85))
        targets.append(VisualTarget(tid, "text", (x, y, bw, bh), .45, score, source="text", text_score=score))
        tid += 1
        if len(targets) >= 8:
            break
    return targets


def _motion_targets(frame: np.ndarray, prev: np.ndarray | None, offset: int = 2000) -> list[VisualTarget]:
    if prev is None:
        return []
    g1 = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, .5, 2, 15, 2, 5, 1.2, 0)
    mag, _ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    threshold = float(np.percentile(mag, 88))
    mask = np.uint8(mag >= max(0.8, threshold)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape[:2]
    out: list[VisualTarget] = []
    for i, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:6]):
        x, y, bw, bh = cv2.boundingRect(c)
        area = (bw * bh) / max(1.0, w*h)
        if area < .004:
            continue
        roi = mag[y:y+bh, x:x+bw]
        score = float(np.clip(np.mean(roi) / 8.0, 0, 1)) if roi.size else .0
        out.append(VisualTarget(offset+i, "motion", (x,y,bw,bh), .55, score, source="motion", action_score=score))
    return out


def _normalize_box(box: tuple[int,int,int,int], w: int, h: int) -> tuple[float,float,float,float]:
    x,y,bw,bh = box
    return x/w, y/h, bw/w, bh/h


def importance_score(target: VisualTarget, policy: ReframingPolicy, frame_w: int, frame_h: int) -> float:
    area = np.clip((target.bbox[2]*target.bbox[3])/(frame_w*frame_h), 0, 1)
    cx, cy = target.center
    centrality = 1.0 - min(1.0, abs(cx/frame_w-.5)*1.7 + abs(cy/frame_h-.5)*.45)
    category_weight = policy.weights.get(target.category, policy.weights.get("object", .25))
    semantic = target.semantic_score
    motion = target.action_score if target.category == "motion" else min(1.0, np.hypot(*target.velocity) * 4.0)
    score = (
        category_weight * (.50 + .50 * target.confidence)
        + .18 * min(1.0, area * 16.0)
        + .12 * target.persistence
        + .10 * centrality
        + .12 * motion
        + .08 * target.text_score
        + .08 * semantic
    )
    return float(np.clip(score, 0, 1))


def _crop_rect_normalized(state: CameraState, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
    crop_h = min(1.0, 1.0 / max(1e-6, state.scale))
    crop_w = crop_h * (9.0 / 16.0) * (frame_h / max(1.0, frame_w))
    crop_w = min(1.0, crop_w)
    x = float(np.clip(state.center_x - crop_w / 2.0, 0.0, 1.0 - crop_w))
    y = float(np.clip(state.center_y - crop_h / 2.0, 0.0, 1.0 - crop_h))
    return x, y, crop_w, crop_h


def _intersection_fraction(crop: tuple[float, float, float, float], target: VisualTarget, frame_w: int, frame_h: int) -> float:
    cx, cy, cw, ch = crop
    x, y, bw, bh = target.bbox
    tx, ty, tw, th = x / frame_w, y / frame_h, bw / frame_w, bh / frame_h
    ix1, iy1 = max(cx, tx), max(cy, ty)
    ix2, iy2 = min(cx + cw, tx + tw), min(cy + ch, ty + th)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return float((iw * ih) / max(1e-9, tw * th))


def _caption_penalty(state: CameraState, targets: list[VisualTarget], frame_w: int, frame_h: int) -> float:
    # Measure targets after applying the proposed crop, so caption-safe composition
    # matches the final 9:16 coordinates instead of source-frame coordinates.
    crop_x, crop_y, crop_w, crop_h = _crop_rect_normalized(state, frame_w, frame_h)
    penalty = 0.0
    for target in targets:
        if target.category not in {"face", "person", "object", "screen", "text", "motion"}:
            continue
        tx, ty, tw, th = target.bbox
        source_cx = (tx + tw / 2.0) / frame_w
        source_cy = (ty + th / 2.0) / frame_h
        visible_x = (source_cx - crop_x) / max(1e-6, crop_w)
        visible_y = (source_cy - crop_y) / max(1e-6, crop_h)
        if 0.0 <= visible_x <= 1.0 and REFRAME_CAPTION_TOP <= visible_y <= REFRAME_CAPTION_BOTTOM:
            visibility = min(1.0, _intersection_fraction((crop_x, crop_y, crop_w, crop_h), target, frame_w, frame_h))
            penalty += 0.09 * min(1.0, target.importance) * visibility
    return min(0.35, penalty)


def choose_focus(targets: list[VisualTarget], policy: ReframingPolicy, frame_w: int, frame_h: int, previous: CameraState | None = None) -> tuple[float, float, float]:
    if not targets:
        return (previous.center_x if previous else .5, previous.center_y if previous else .5, previous.scale if previous else 1.0)
    scored = [(importance_score(t, policy, frame_w, frame_h), t) for t in targets]
    scored.sort(key=lambda z: z[0], reverse=True)
    best_score, best = scored[0]
    companions = [t for s, t in scored[1:] if s >= best_score - 0.14]
    # Preserve nearby complementary regions (speaker + reaction, player + ball,
    # presenter + slide) while avoiding unrelated low-value targets.
    chosen = [best] + companions[:2]
    weights = [max(.1, importance_score(t, policy, frame_w, frame_h)) for t in chosen]
    xs = [t.center[0] / frame_w for t in chosen]
    ys = [t.center[1] / frame_h for t in chosen]
    cx = float(np.average(xs, weights=weights))
    cy = float(np.average(ys, weights=weights))
    spread_x = max(xs) - min(xs) if len(xs) > 1 else 0.0
    spread_y = max(ys) - min(ys) if len(ys) > 1 else 0.0
    spread = max(spread_x, spread_y * .65)
    scale = policy.preferred_scale / (1.0 + min(.7, spread * 1.8))
    size = np.mean([np.sqrt(max(1e-6, (t.bbox[2] * t.bbox[3]) / (frame_w * frame_h))) for t in chosen])
    scale += float(np.clip(size * 2.0 - .12, -.10, .10))
    scale = float(np.clip(scale, REFRAME_MIN_SCALE, min(policy.max_scale, REFRAME_MAX_SCALE)))

    # Directional look/action room. Apply only when motion confidence is meaningful.
    vx = float(np.mean([t.direction[0] for t in chosen])) if chosen else 0.0
    if abs(vx) > .02:
        cx += float(np.clip(vx * .25, -.10, .10))
    # Preserve vertical action room as well for sports/action scenes.
    vy = float(np.mean([t.direction[1] for t in chosen])) if chosen else 0.0
    if abs(vy) > .03:
        cy += float(np.clip(vy * .18, -.06, .06))
    cx = float(np.clip(cx, TRACKING_MIN_X, TRACKING_MAX_X))
    cy = float(np.clip(cy, .18, .82))
    return cx, cy, scale


def _crop_objective(
    state: CameraState,
    targets: list[VisualTarget],
    policy: ReframingPolicy,
    frame_w: int,
    frame_h: int,
    previous: CameraState | None,
) -> float:
    crop = _crop_rect_normalized(state, frame_w, frame_h)
    if crop[2] <= 0 or crop[3] <= 0:
        return -10.0
    from math import hypot
    scored = [(t, importance_score(t, policy, frame_w, frame_h)) for t in targets]
    if not scored:
        return -_caption_penalty(state, targets, frame_w, frame_h)
    coverage = 0.0
    weight_sum = 0.0
    for target, score in scored[:6]:
        coverage += _intersection_fraction(crop, target, frame_w, frame_h) * score
        weight_sum += score
    coverage /= max(1e-6, weight_sum)

    # Keep the composition from clipping the most important target.
    primary_visibility = _intersection_fraction(crop, scored[0][0], frame_w, frame_h)
    movement_penalty = 0.0
    zoom_penalty = 0.0
    if previous is not None:
        movement_penalty = hypot(state.center_x - previous.center_x, state.center_y - previous.center_y) * 0.55
        zoom_penalty = abs(state.scale - previous.scale) * 0.9
    wide_bonus = 0.02 if policy.preserve_wide and state.scale <= policy.preferred_scale + .015 else 0.0
    return float(
        coverage * 1.0
        + primary_visibility * 0.55
        + wide_bonus
        + policy.weights.get("composition", .25) * .08
        - movement_penalty
        - zoom_penalty
        - _caption_penalty(state, targets, frame_w, frame_h)
    )


def optimize_crop(
    desired: CameraState,
    targets: list[VisualTarget],
    frame_w: int,
    frame_h: int,
    policy: ReframingPolicy,
    previous: CameraState | None = None,
) -> CameraState:
    """Choose the best valid 9:16 crop near the desired state, then rate-limit it."""
    base = CameraState(
        float(np.clip(desired.center_x, TRACKING_MIN_X, TRACKING_MAX_X)),
        float(np.clip(desired.center_y, .16, .84)),
        float(np.clip(desired.scale, REFRAME_MIN_SCALE, min(policy.max_scale, REFRAME_MAX_SCALE))),
    )
    candidates = [base]
    samples = max(3, int(REFRAME_OPTIMIZATION_SAMPLES))
    offsets = np.linspace(-.06, .06, min(5, samples))
    scales = np.linspace(max(REFRAME_MIN_SCALE, base.scale - .03), min(REFRAME_MAX_SCALE, base.scale + .03), min(3, samples))
    for dx in offsets:
        for dy in offsets[::2]:
            for scale in scales:
                candidates.append(CameraState(base.center_x + float(dx), base.center_y + float(dy), float(scale)))
    best = max(candidates, key=lambda state: _crop_objective(state, targets, policy, frame_w, frame_h, previous))
    state = CameraState(float(np.clip(best.center_x, TRACKING_MIN_X, TRACKING_MAX_X)), float(np.clip(best.center_y, .16, .84)), float(np.clip(best.scale, REFRAME_MIN_SCALE, REFRAME_MAX_SCALE)))
    if previous is None:
        return state

    max_dx = REFRAME_MAX_CROP_SPEED
    max_dy = REFRAME_MAX_CROP_SPEED * .75
    dx = float(np.clip(state.center_x - previous.center_x, -max_dx, max_dx))
    dy = float(np.clip(state.center_y - previous.center_y, -max_dy, max_dy))
    dz = float(np.clip(state.scale - previous.scale, -REFRAME_MAX_ZOOM_SPEED, REFRAME_MAX_ZOOM_SPEED))
    alpha = float(np.clip(policy.responsive, .08, .85))
    state.center_x = float(previous.center_x + dx * alpha)
    state.center_y = float(previous.center_y + dy * alpha)
    state.scale = float(np.clip(previous.scale + dz * alpha, REFRAME_MIN_SCALE, REFRAME_MAX_SCALE))
    return state


def detect_focus_events(
    frames: list[tuple[float, np.ndarray]],
    targets_by_frame: list[list[VisualTarget]],
    camera_path: list[tuple[float, float, float, float]],
    policy: ReframingPolicy,
) -> list[FocusEvent]:
    events: list[FocusEvent] = []
    previous_category: str | None = None
    previous_score = 0.0
    for idx, ((t, frame), targets) in enumerate(zip(frames, targets_by_frame)):
        if not targets:
            continue
        scored = [(importance_score(target, policy, frame.shape[1], frame.shape[0]), target) for target in targets]
        scored.sort(key=lambda item: item[0], reverse=True)
        score, target = scored[0]
        category = target.category
        if previous_category is not None and category != previous_category:
            delta = score - previous_score
            if delta >= REFRAME_TARGET_SWITCH_THRESHOLD or target.source in {"screen", "text", "strong_detector"}:
                events.append(FocusEvent(float(t), "focus_change", previous_category, category, float(score), "visual importance changed"))
        previous_category = category
        previous_score = score
    return events


def apply_strategy_responsiveness(policy: ReframingPolicy, strategy: str | None) -> ReframingPolicy:
    """Scale a policy's responsiveness by the caller's manual/AI-chosen strategy.

    Each content-type policy already has a tuned baseline `responsive` value
    (e.g. sports pans faster than a talking head by default). This applies a
    multiplier on top of that baseline instead of replacing it, so
    "smooth_face" reliably reads as smoother and "dynamic_face" as snappier
    than the mode's default, without discarding the mode-specific tuning.
    "auto"/"center"/unrecognized values leave the policy untouched.
    """
    s = str(strategy or "auto").lower()
    multiplier = {"dynamic_face": 1.35, "hybrid": 1.05, "smooth_face": 0.75}.get(s)
    if multiplier is None:
        return policy
    from dataclasses import replace
    return replace(policy, responsive=float(np.clip(policy.responsive * multiplier, 0.06, 0.90)))


def estimate_camera_path(
    frames: list[tuple[float, np.ndarray]],
    content_type: str | None = None,
    detector: Any | None = None,
    strategy: str | None = "auto",
) -> tuple[list[tuple[float,float,float,float]], CameraState, str, float]:
    """Estimate sparse (t,x,y,scale) camera path using shared perception.

    `detector` is an optional adapter exposing ``detect(frame)`` and returning
    detections with category/bbox/confidence. This keeps the strong detector
    entirely optional while making A/B comparisons affect the actual planner.

    `strategy` (the AI-chosen or manually-overridden reframing strategy —
    smooth_face/dynamic_face/hybrid/center/auto) scales the chosen policy's
    responsiveness; see `apply_strategy_responsiveness`.
    """
    if not frames:
        return [], CameraState(), ReframeMode.UNKNOWN.value, 0.0
    raw_targets: list[list[VisualTarget]] = []
    face_counts, screen_scores, motion_scores = [], [], []
    per_frame_face_centers: list[list[tuple[float, float]]] = []
    prev = None
    for _t, frame in frames:
        targets = perceive(frame, prev)
        if detector is not None:
            try:
                detections = detector.detect(frame)
                next_id = 5000
                for det in detections:
                    targets.append(VisualTarget(
                        target_id=next_id, category=str(det.category), bbox=det.bbox,
                        confidence=float(det.confidence), importance=float(det.confidence), source=getattr(det, "source", "strong_detector"),
                    ))
                    next_id += 1
            except Exception:
                # Optional perception must never break the base engine.
                pass
        raw_targets.append(targets)
        h0, w0 = frame.shape[:2]
        face_targets = [t for t in targets if t.category == "face"]
        per_frame_face_centers.append([(t.center[0] / max(1, w0), t.center[1] / max(1, h0)) for t in face_targets])
        screens = [t.importance for t in targets if t.category == "screen"]
        motions = [t.action_score for t in targets if t.category == "motion"]
        face_counts.append(len(face_targets)); screen_scores.append(max(screens, default=0.0)); motion_scores.append(max(motions, default=0.0))
        prev = frame
    mode, conf = classify_content(content_type, face_counts, screen_scores, motion_scores)
    policy = apply_strategy_responsiveness(policy_for_mode(mode, conf), strategy)

    # A persistent corner-positioned face across the clip (see
    # detect_facecam_region's docstring) is very likely a webcam/reaction
    # overlay rather than something the camera should be "pulled toward the
    # center" for -- boost it so it competes on equal footing regardless of
    # its position instead of being penalized by the normal centrality term.
    # The boost itself is applied per-frame below (once frame w/h -- needed
    # to normalize each target's pixel-space bbox -- is back in scope).
    facecam_hint = detect_facecam_region(per_frame_face_centers)

    path: list[tuple[float,float,float,float]] = []
    prev_state: CameraState | None = None
    last_change = -1e9
    for i, ((t, frame), targets) in enumerate(zip(frames, raw_targets)):
        h, w = frame.shape[:2]
        # Estimate local velocity from same-category nearest target in previous sample.
        if i > 0:
            old = raw_targets[i-1]
            for target in targets:
                same = [o for o in old if o.category == target.category]
                if same:
                    nearest = min(same, key=lambda o: abs(o.center[0] - target.center[0]) + abs(o.center[1]-target.center[1]))
                    target.velocity = ((target.center[0]-nearest.center[0]) / max(1,w), (target.center[1]-nearest.center[1]) / max(1,h))
                    target.direction = target.velocity
                    target.persistence = .75
        if facecam_hint is not None:
            hint_cx, hint_cy = facecam_hint
            for target in targets:
                if target.category != "face":
                    continue
                tcx, tcy = target.center[0] / max(1, w), target.center[1] / max(1, h)
                if abs(tcx - hint_cx) < 0.08 and abs(tcy - hint_cy) < 0.08:
                    target.confidence = max(target.confidence, 0.95)
                    target.importance = max(target.importance, 0.95)
                    target.persistence = max(target.persistence, 1.0)
        desired = CameraState(*choose_focus(targets, policy, w, h, prev_state))
        if prev_state is not None:
            # Direction/scale planning can trigger a focus change without a shot cut.
            distance = abs(desired.center_x-prev_state.center_x) + abs(desired.center_y-prev_state.center_y)
            if distance < REFRAME_TARGET_SWITCH_THRESHOLD and (t-last_change) < REFRAME_MIN_TARGET_HOLD:
                desired.center_x, desired.center_y = prev_state.center_x, prev_state.center_y
            else:
                last_change = t
            desired = optimize_crop(desired, targets, w, h, policy, prev_state)
        prev_state = desired
        path.append((float(t), desired.center_x, desired.center_y, desired.scale))
    return path, (prev_state or CameraState()), mode, conf
