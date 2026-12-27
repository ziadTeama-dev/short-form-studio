"""Sparse, CPU-first visual-motion proxies for short-form discovery.

The detector samples a tiny grayscale frame at 1 Hz and estimates dense optical
flow between adjacent samples. It emits only timestamped motion-intensity
changes. It does not identify people, objects, sports actions, gameplay events,
reactions, or their semantic cause. All scores are uncalibrated heuristics.

This extra decode is opt-in because long sources incur additional CPU time.
Frames are streamed from FFmpeg and optical flow runs on 160x90 images to keep
memory bounded. Results can be cached by source identity and detector version.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from statistics import median
from typing import Any

from .ffmpeg_utils import find_ffmpeg

_LOG = logging.getLogger(__name__)
_WIDTH = 160
_HEIGHT = 90
_FPS = 1.0
_VERSION = 1


def _read_exact_or_eof(stream: Any, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def events_from_motion_levels(
    levels: list[tuple[float, float]],
    *,
    sample_fps: float = _FPS,
    max_events: int = 120,
) -> list[dict[str, Any]]:
    """Detect changes in estimated flow magnitude from sequential frame pairs.

    Each ``(mean_magnitude, p90_magnitude)`` pair represents one interval of
    length ``1 / sample_fps``. The strength is an uncalibrated signal score,
    not the probability that an action or reaction occurred.
    """
    fps = max(0.25, float(sample_fps))
    step = 1.0 / fps
    rows: list[tuple[float, float]] = []
    raw: list[dict[str, Any]] = []
    for index, pair in enumerate(levels):
        mean_mag = max(0.0, float(pair[0]))
        p90_mag = max(0.0, float(pair[1]))
        history = [row[0] for row in rows[max(0, len(rows) - 12):]]
        rows.append((mean_mag, p90_mag))
        if len(history) < 4:
            continue
        baseline = median(history)
        delta = mean_mag - baseline
        ratio = mean_mag / max(0.15, baseline)
        # Mean optical flow is diluted by static background pixels, so a small
        # but high-motion region should be allowed through when p90 confirms it.
        if ratio < 2.4 or delta < 0.35 or p90_mag < 2.5:
            continue
        strength = min(0.82, 0.45 + (ratio - 2.4) * 0.06 + max(0.0, delta - 0.35) * 0.02)
        raw.append({
            "event_type": "motion_spike",
            "start_time": round(index * step, 3),
            "end_time": round((index + 1) * step, 3),
            "confidence": round(max(0.45, strength), 3),
            "provenance": "visual_signal_heuristic",
            "detector": "sparse_optical_flow_v1",
            "features": {
                "mean_flow_magnitude": round(mean_mag, 3),
                "p90_flow_magnitude": round(p90_mag, 3),
                "baseline_mean_magnitude": round(baseline, 3),
                "relative_change": round(ratio, 3),
            },
        })

    # Merge adjacent elevated-flow intervals without making semantic claims.
    merged: list[dict[str, Any]] = []
    for event in raw:
        if merged and float(event["start_time"]) <= float(merged[-1]["end_time"]) + step * 0.25:
            previous = merged[-1]
            previous["end_time"] = round(max(float(previous["end_time"]), float(event["end_time"])), 3)
            previous["confidence"] = round(max(float(previous["confidence"]), float(event["confidence"])), 3)
            if float(event["features"]["p90_flow_magnitude"]) > float(previous["features"]["p90_flow_magnitude"]):
                previous["features"]["p90_flow_magnitude"] = event["features"]["p90_flow_magnitude"]
            previous["features"]["max_relative_change"] = max(
                float(previous["features"].get("max_relative_change", 0.0)),
                float(event["features"]["relative_change"]),
            )
        else:
            merged.append(dict(event))
    limit = max(0, int(max_events))
    if len(merged) > limit:
        merged = sorted(merged, key=lambda event: float(event["confidence"]), reverse=True)[:limit]
    return sorted(merged, key=lambda event: float(event["start_time"]))


def analyze_visual_motion_events(
    input_path: str | Path,
    *,
    cache_path: str | Path | None = None,
    sample_fps: float = _FPS,
    max_events: int = 120,
) -> list[dict[str, Any]]:
    """Stream sparse scaled grayscale frames and return optical-flow events.

    Missing OpenCV/FFmpeg and decode failures return an empty list so this
    experimental feature never blocks normal transcript/scene discovery.
    """
    cache = Path(cache_path) if cache_path else None
    if cache and cache.is_file():
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("version") == _VERSION and isinstance(payload.get("events"), list):
                return payload["events"]
        except Exception:
            pass

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return []
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        _LOG.warning("Optional visual-motion analysis skipped because OpenCV/NumPy is unavailable: %s", exc)
        return []

    fps = max(0.25, min(2.0, float(sample_fps)))
    frame_size = _WIDTH * _HEIGHT
    process: subprocess.Popen[bytes] | None = None
    levels: list[tuple[float, float]] = []
    previous = None
    try:
        process = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-v", "error", "-i", str(Path(input_path)),
                "-vf", f"fps={fps:g},scale={_WIDTH}:{_HEIGHT}:flags=area,format=gray",
                "-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert process.stdout is not None
        while True:
            raw = _read_exact_or_eof(process.stdout, frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((_HEIGHT, _WIDTH))
            if previous is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous, frame, None, 0.5, 2, 9, 2, 5, 1.1, 0,
                )
                magnitude, _angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                levels.append((float(np.mean(magnitude)), float(np.percentile(magnitude, 90))))
            previous = frame.copy()
        process.stdout.close()
        return_code = process.wait(timeout=30)
        if return_code != 0:
            _LOG.warning("Visual-motion extraction failed with FFmpeg exit code %s", return_code)
            return []
    except Exception as exc:
        _LOG.warning("Optional visual-motion extraction skipped: %s", str(exc)[:240])
        if process is not None:
            try:
                process.kill()
                process.wait(timeout=5)
            except Exception:
                pass
        return []

    events = events_from_motion_levels(levels, sample_fps=fps, max_events=max_events)
    if cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temp = cache.with_suffix(cache.suffix + ".tmp")
            temp.write_text(json.dumps({"version": _VERSION, "events": events}, ensure_ascii=False), encoding="utf-8")
            temp.replace(cache)
        except Exception as exc:
            _LOG.debug("Could not cache visual-motion analysis: %s", exc)
    return events
