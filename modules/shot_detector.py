"""Fast FFmpeg-native shot/scene boundary detection.

The detector intentionally stays FFmpeg-native so the project does not need a
second video decoding stack.  It returns stable shot intervals that can be used
both by Gemini as visual context and by the renderer to reset reframing per shot.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .ffmpeg_utils import find_ffmpeg, probe_media, run_command

_PTS_RE = re.compile(r"pts_time:([-+]?\d+(?:\.\d+)?)")


def _dedupe_boundaries(values: Iterable[float], duration: float, min_shot_duration: float) -> list[float]:
    duration = max(0.1, float(duration))
    minimum = max(0.05, float(min_shot_duration))
    candidates = sorted({round(max(0.0, min(duration, float(v))), 3) for v in values})
    out = [0.0]
    for value in candidates:
        if value <= 0.0 or value >= duration:
            continue
        if value - out[-1] >= minimum:
            out.append(value)
    if duration - out[-1] < minimum and len(out) > 1:
        out.pop()
    if out[-1] < duration:
        out.append(round(duration, 3))
    return out


def detect_scene_cuts(
    input_path: str | Path,
    *,
    threshold: float = 0.30,
    min_shot_duration: float = 0.50,
    start_time: float = 0.0,
    end_time: float | None = None,
    timeout: int = 900,
) -> list[float]:
    """Return cut timestamps relative to the source timeline, including no 0/end markers."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return []
    path = Path(input_path)
    meta = probe_media(path)
    duration = float(meta["duration"])
    start = max(0.0, min(float(start_time), duration))
    end = duration if end_time is None else max(start, min(float(end_time), duration))
    if end - start < max(0.2, min_shot_duration):
        return []

    # select+showinfo is significantly cheaper than decoding frames into Python
    # and keeps the detector independent of OpenCV/Pillow implementation details.
    filter_expr = f"select='gt(scene,{max(0.05, min(0.95, float(threshold))):.3f})',showinfo"
    command = [
        ffmpeg, "-hide_banner", "-v", "info",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
        "-vf", filter_expr,
        "-an", "-sn", "-dn", "-f", "null", "-",
    ]
    result = run_command(command, timeout=timeout)
    log = (result.stderr or "") + "\n" + (result.stdout or "")
    raw = [float(match.group(1)) for match in _PTS_RE.finditer(log)]
    # Seeking can cause the filter timestamps to be relative to the seek point,
    # depending on the FFmpeg build. Re-anchor when the first cut is implausibly
    # before the requested source start.
    if raw and start > 0.0 and max(raw) <= (end - start + 0.25):
        raw = [start + value for value in raw]
    return [x for x in _dedupe_boundaries(raw, duration, min_shot_duration) if x > start and x < end]


def build_shot_boundaries(
    cuts: Iterable[float],
    duration: float,
    *,
    min_shot_duration: float = 0.50,
) -> list[float]:
    """Turn cut timestamps into a clean [0, ..., duration] boundary list."""
    return _dedupe_boundaries(cuts, duration, min_shot_duration)


def shot_intervals(
    boundaries: Iterable[float],
    start_time: float,
    end_time: float,
    *,
    min_duration: float = 0.30,
) -> list[tuple[float, float]]:
    """Intersect source shot intervals with a clip window."""
    start = float(start_time)
    end = float(end_time)
    points = sorted({start, end, *(float(x) for x in boundaries if start < float(x) < end)})
    intervals: list[tuple[float, float]] = []
    for a, b in zip(points, points[1:]):
        if b - a >= min_duration:
            intervals.append((round(a, 3), round(b, 3)))
    return intervals or [(round(start, 3), round(end, 3))]
