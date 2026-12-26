"""Shared face/person subject detection.

Extracted from ``video_processor.py`` so both the editorial reframing engine
(``video_processor.estimate_editorial_focus_track``) and the content-aware
engine (``reframing.estimate_camera_path``) can use the same detection
quality instead of two different implementations drifting apart. Living in
its own module also avoids a circular import: ``video_processor`` imports
from ``reframing``, so ``reframing`` cannot import detection helpers back
from ``video_processor`` directly.

Detection is layered, cheapest-first:
    1. Frontal face cascade (fast, the common case).
    2. A single upscaled retry (catches small/distant faces).
    3. Profile-face cascade, tried on the frame and its mirror (catches
       side-on faces the frontal cascade misses entirely).
    4. Body fallback (upper-body / full-body cascades, then HOG as a last
       resort) for frames where no face is detected at all — someone
       turned away, a distant/back-of-head shot, etc.

None of this is a claim of general "any content" object understanding —
it's still classical CV (Haar cascades + HOG), not a learned detector. It
measurably widens what counts as a "subject" beyond front-facing faces,
which is the specific, bounded thing it's for.
"""
from __future__ import annotations

import cv2
import numpy as np

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_PROFILE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)
_UPPERBODY_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_upperbody.xml")
_FULLBODY_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_fullbody.xml")
_HOG = cv2.HOGDescriptor()
_HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def detect_faces(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Robust face detection for small/profile faces and imperfect lighting."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.08, minNeighbors=5, minSize=(40, 40)
    )
    out = [tuple(map(int, box)) for box in faces]
    if out:
        return out

    # Small faces are frequently missed at 640px. A single 1.5x retry is
    # substantially more reliable while keeping the normal path inexpensive.
    enlarged = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    retry = _FACE_CASCADE.detectMultiScale(
        enlarged, scaleFactor=1.05, minNeighbors=3, minSize=(42, 42)
    )
    if len(retry):
        return [tuple(int(v / 1.5) for v in (x, y, w, h)) for x, y, w, h in retry]

    # Profile-face fallback, then mirrored profile detection for the opposite side.
    profile = _PROFILE_CASCADE.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=3, minSize=(40, 40))
    if len(profile):
        return [tuple(map(int, box)) for box in profile]
    mirrored = cv2.flip(gray, 1)
    profile_m = _PROFILE_CASCADE.detectMultiScale(mirrored, scaleFactor=1.08, minNeighbors=3, minSize=(40, 40))
    width = gray.shape[1]
    return [(int(width - x - w), int(y), int(w), int(h)) for x, y, w, h in profile_m]


def detect_people(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Fast body fallback for profile/side-view shots where faces are missed.

    Haar upper/full-body cascades are used first because they are substantially
    cheaper than HOG on CPU. HOG remains a last-resort detector for difficult
    frames only.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    boxes: list[tuple[int, int, int, int]] = []
    for detector, scale, neighbors, min_size in (
        (_UPPERBODY_CASCADE, 1.06, 4, (45, 75)),
        (_FULLBODY_CASCADE, 1.05, 3, (45, 100)),
    ):
        if detector.empty():
            continue
        found = detector.detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors, minSize=min_size)
        boxes.extend(tuple(map(int, b)) for b in found)
        if len(boxes) >= 2:
            break
    if not boxes:
        # One HOG pass is kept as a safety net, but only after the fast cascades fail.
        found, weights = _HOG.detectMultiScale(frame, winStride=(16, 16), padding=(8, 8), scale=1.05)
        for box, weight in zip(found, weights):
            x, y, w, h = map(int, box)
            if float(weight) >= 0.45 and w >= 50 and h >= 95:
                boxes.append((x, y, w, h))

    # Strong spatial dedupe.
    out: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        if any(abs(cx - (bx + bw / 2)) < 0.30 * max(w, bw) and abs(cy - (by + bh / 2)) < 0.30 * max(h, bh) for bx, by, bw, bh in out):
            continue
        out.append(box)
    return out[:6]


def subject_candidates(frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], str]]:
    """Return face-first candidates, with expensive full-body fallback only when needed."""
    faces = detect_faces(frame)
    # Avoid running HOG on every frame: it is much more expensive than the
    # cascade path and contributes little once two reliable faces are visible.
    if len(faces) >= 2:
        return [(box, "face") for box in faces]
    people = detect_people(frame)
    candidates: list[tuple[tuple[int, int, int, int], str]] = [(box, "face") for box in faces]
    for pbox in people:
        px, py, pw, ph = pbox
        pcx, pcy = px + pw / 2, py + ph / 2
        if any(abs(pcx - (fx + fw / 2)) < 0.35 * max(pw, fw) and abs(pcy - (fy + fh / 2)) < 0.35 * max(ph, fh) for (fx, fy, fw, fh), _ in candidates):
            continue
        candidates.append((pbox, "person"))
    return candidates[:6]


def detect_subject_center(frame: np.ndarray) -> float | None:
    faces = detect_faces(frame)
    if not faces:
        return None
    x, _, w, _ = max(faces, key=lambda b: b[2] * b[3])
    return float(x + w / 2.0) / max(1, frame.shape[1])
