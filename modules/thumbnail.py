"""Automatic cover-frame (thumbnail) selection for rendered clips.

TikTok, Reels, and Shorts all show a static cover frame before the viewer
taps play, and it measurably affects tap-through the same way a YouTube
thumbnail does — a blurry, mid-blink, or empty-frame default (whatever
frame the platform grabs) is a wasted opportunity. This module samples a
handful of candidate frames from the *early* part of a clip (where the hook
lives), scores each one, and exports the best one as a JPG the creator can
use directly as a manual cover upload.

Scoring is a simple, explainable heuristic — not a claim of aesthetic
judgment:
    * sharpness (Laplacian variance) — penalizes motion-blur / out-of-focus
      frames, which is the single biggest cause of a bad auto-picked cover.
    * face presence + size — a visible, reasonably sized face outperforms an
      empty establishing shot for most talking-head / reaction content.
      Face detection is best-effort: content with no faces (gameplay,
      screen recordings, b-roll) simply scores on sharpness alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ffmpeg_utils import find_ffmpeg, probe_media, run_command

_FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _face_cascade
    if _face_cascade is None:
        try:
            cascade = cv2.CascadeClassifier(_FACE_CASCADE_PATH)
            _face_cascade = cascade if not cascade.empty() else False
        except Exception:
            _face_cascade = False
    return _face_cascade or None


def score_sharpness(frame_bgr: np.ndarray) -> float:
    """Higher is sharper. Laplacian variance is a standard focus/blur proxy."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_face_presence(frame_bgr: np.ndarray) -> float:
    """Returns 0.0 with no detected face, otherwise a bonus scaled by the
    largest face's area fraction (a bigger, closer face scores higher, up to
    a cap so one giant face doesn't totally dominate the sharpness signal).
    """
    cascade = _get_face_cascade()
    if cascade is None:
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return 0.0
    frame_area = max(1, frame_bgr.shape[0] * frame_bgr.shape[1])
    largest_area = max(int(w) * int(h) for (_, _, w, h) in faces)
    area_fraction = min(0.35, largest_area / frame_area)
    return area_fraction


def score_frame(frame_bgr: np.ndarray, *, sharpness_weight: float = 1.0, face_weight: float = 4000.0) -> float:
    """Combine sharpness and face presence into one comparable score.

    The weights are tuned so a normally-focused frame with a clear face
    outscores a very sharp frame with no face, without letting face
    presence completely override a genuinely unusable (blurry) frame.
    """
    sharpness = score_sharpness(frame_bgr)
    face = score_face_presence(frame_bgr)
    return sharpness_weight * sharpness + face_weight * face


@dataclass(frozen=True)
class CoverFrameCandidate:
    timestamp: float
    score: float
    sharpness: float
    face_fraction: float


def _sample_timestamps(clip_duration: float, count: int) -> list[float]:
    """Bias sampling toward the first ~55% of the clip, where the hook lives,
    while still covering the rest so a cover isn't picked from a black
    intro frame or a hard cut artifact right at t=0.
    """
    clip_duration = max(0.2, float(clip_duration))
    count = max(1, int(count))
    hook_window_end = min(clip_duration, max(0.5, clip_duration * 0.55))
    hook_count = max(1, round(count * 0.7))
    tail_count = max(0, count - hook_count)

    timestamps: list[float] = []
    for i in range(hook_count):
        frac = (i + 1) / (hook_count + 1)
        timestamps.append(min(clip_duration - 0.05, 0.15 + frac * (hook_window_end - 0.15)))
    if tail_count:
        for i in range(tail_count):
            frac = (i + 1) / (tail_count + 1)
            timestamps.append(min(clip_duration - 0.05, hook_window_end + frac * (clip_duration - hook_window_end)))
    return sorted(t for t in timestamps if t > 0)


def _extract_frame_array(ffmpeg: str, input_path: Path, timestamp: float) -> np.ndarray | None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "frame.jpg"
        result = run_command(
            [ffmpeg, "-hide_banner", "-v", "error", "-ss", f"{timestamp:.3f}", "-i", str(input_path),
             "-frames:v", "1", "-q:v", "2", str(out)],
            timeout=30,
        )
        if result.returncode != 0 or not out.exists():
            return None
        frame = cv2.imread(str(out))
        return frame


def pick_cover_frame_timestamp(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    *,
    candidate_count: int = 7,
) -> CoverFrameCandidate | None:
    """Sample and score candidate frames; return the best one's timestamp
    (absolute, source-timeline seconds) without writing any file. Kept
    separate from the export step so the scoring logic is testable without
    round-tripping through JPEG encode/decode of a real clip.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    path = Path(input_path)
    duration = max(0.1, float(end_time) - float(start_time))
    offsets = _sample_timestamps(duration, candidate_count)
    best: CoverFrameCandidate | None = None
    for offset in offsets:
        ts = float(start_time) + offset
        frame = _extract_frame_array(ffmpeg, path, ts)
        if frame is None:
            continue
        sharpness = score_sharpness(frame)
        face_fraction = score_face_presence(frame)
        total = score_frame(frame)
        candidate = CoverFrameCandidate(timestamp=ts, score=total, sharpness=sharpness, face_fraction=face_fraction)
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def extract_cover_frame(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    output_path: str | Path,
    *,
    candidate_count: int = 7,
    width: int | None = None,
) -> str | None:
    """Pick the best candidate frame and export it as a JPG at full (or
    ``width``-scaled) resolution. Returns the written path, or None if no
    frame could be extracted (missing ffmpeg, unreadable source, etc.) —
    callers should treat a missing cover as non-fatal, since it's a bonus
    asset, not part of the core render.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    best = pick_cover_frame_timestamp(input_path, start_time, end_time, candidate_count=candidate_count)
    if best is None:
        return None
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scale_args: list[str] = []
    if width:
        scale_args = ["-vf", f"scale={int(width)}:-2:flags=bicubic"]
    result = run_command(
        [ffmpeg, "-y", "-hide_banner", "-v", "error", "-ss", f"{best.timestamp:.3f}", "-i", str(input_path),
         "-frames:v", "1", *scale_args, "-q:v", "2", str(out_path)],
        timeout=30,
    )
    if result.returncode != 0 or not out_path.exists():
        return None
    return str(out_path)
