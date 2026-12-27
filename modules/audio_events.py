"""CPU-first acoustic event proxies for candidate discovery.

This module detects measurable audio-level changes only. It does NOT classify
laughter, cheering, anger, excitement, impacts, or any other semantic event.
Every output is tagged as a signal heuristic, with uncalibrated confidence and
its RMS/peak evidence so downstream ranking can preserve that uncertainty.

Audio is decoded in small PCM windows and never loaded as a whole waveform, so
memory usage stays bounded for long recordings. Results can be cached by source
content ID to avoid a repeated full audio pass on later UI sessions.
"""
from __future__ import annotations

import json
import logging
import math
import os
import subprocess
from pathlib import Path
from statistics import median
from typing import Any

from .ffmpeg_utils import find_ffmpeg

_LOG = logging.getLogger(__name__)
_SAMPLE_RATE = 8_000
_VERSION = 1


def _dbfs(value: float, full_scale: float = 32768.0) -> float:
    if value <= 0:
        return -120.0
    return max(-120.0, 20.0 * math.log10(value / full_scale))


def _read_exact_or_eof(stream: Any, count: int) -> bytes:
    """Read up to count bytes; tolerate partial pipe reads on Windows/POSIX."""
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _window_levels(pcm_bytes: bytes) -> tuple[float, float] | None:
    if len(pcm_bytes) < 2:
        return None
    # Audio is signed 16-bit little-endian, mono. NumPy is already an app
    # dependency, but the pure helper remains defensive for optional installs.
    try:
        import numpy as np
        samples = np.frombuffer(pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)], dtype="<i2")
        if samples.size == 0:
            return None
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        peak = float(np.max(np.abs(samples.astype(np.int32))))
    except Exception:
        # Standard-library fallback avoids making this optional analysis fatal.
        import array
        values = array.array("h")
        values.frombytes(pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)])
        if os.sys.byteorder != "little":
            values.byteswap()
        if not values:
            return None
        rms = math.sqrt(sum(float(value) * value for value in values) / len(values))
        peak = max(abs(value) for value in values)
    return _dbfs(rms), _dbfs(peak)


def _merge_adjacent(records: list[dict[str, Any]], gap: float) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for event in sorted(records, key=lambda item: (str(item["event_type"]), float(item["start_time"]))):
        if (
            merged
            and merged[-1]["event_type"] == event["event_type"]
            and float(event["start_time"]) <= float(merged[-1]["end_time"]) + gap
        ):
            previous = merged[-1]
            previous["end_time"] = round(max(float(previous["end_time"]), float(event["end_time"])), 3)
            previous["confidence"] = round(max(float(previous["confidence"]), float(event["confidence"])), 3)
            previous_features = previous.get("features", {})
            event_features = event.get("features", {})
            previous_features["peak_dbfs"] = round(max(float(previous_features.get("peak_dbfs", -120)), float(event_features.get("peak_dbfs", -120))), 2)
            previous_features["max_delta_db"] = round(max(float(previous_features.get("max_delta_db", 0)), float(event_features.get("max_delta_db", 0))), 2)
            previous["features"] = previous_features
        else:
            merged.append(dict(event))
    return sorted(merged, key=lambda item: float(item["start_time"]))


def events_from_levels(
    levels: list[tuple[float, float]],
    *,
    window_seconds: float = 0.5,
    max_events: int = 120,
) -> list[dict[str, Any]]:
    """Detect non-semantic energy spikes, transitions, and sustained near-silence.

    ``levels`` contains one (RMS dBFS, peak dBFS) tuple per sequential window.
    Confidence is an uncalibrated heuristic strength—not a probability that a
    laugh, impact, or emotional reaction occurred.
    """
    step = max(0.1, float(window_seconds))
    rows: list[dict[str, float]] = []
    events: list[dict[str, Any]] = []
    silence_start: int | None = None

    for index, pair in enumerate(levels):
        rms_dbfs, peak_dbfs = float(pair[0]), float(pair[1])
        rows.append({"rms_dbfs": rms_dbfs, "peak_dbfs": peak_dbfs})
        start = index * step
        end = start + step
        history = [row["rms_dbfs"] for row in rows[max(0, index - 12):index]]
        baseline = median(history) if len(history) >= 4 else None

        if rms_dbfs <= -45.0:
            if silence_start is None:
                silence_start = index
        else:
            if silence_start is not None:
                silence_end = index
                duration = (silence_end - silence_start) * step
                if duration >= 1.0:
                    events.append({
                        "event_type": "near_silence",
                        "start_time": round(silence_start * step, 3),
                        "end_time": round(silence_end * step, 3),
                        "confidence": round(min(0.62, 0.42 + min(0.20, duration / 20.0)), 3),
                        "provenance": "signal_heuristic",
                        "detector": "rms_window_heuristic_v1",
                        "features": {"min_rms_dbfs": round(min(row["rms_dbfs"] for row in rows[silence_start:silence_end]), 2)},
                    })
                silence_start = None

        if baseline is None:
            continue
        delta = rms_dbfs - baseline
        # Require a relative rise and an audible absolute level. Music/voices
        # can trigger this; no semantic meaning is inferred.
        if delta >= 9.0 and rms_dbfs > -50.0 and peak_dbfs > -42.0:
            confidence = min(0.82, 0.45 + (delta - 9.0) * 0.025 + min(15.0, max(0.0, peak_dbfs + 42.0)) * 0.004)
            events.append({
                "event_type": "energy_spike",
                "start_time": round(start, 3),
                "end_time": round(end, 3),
                "confidence": round(max(0.45, confidence), 3),
                "provenance": "signal_heuristic",
                "detector": "rms_window_heuristic_v1",
                "features": {
                    "rms_dbfs": round(rms_dbfs, 2),
                    "peak_dbfs": round(peak_dbfs, 2),
                    "baseline_rms_dbfs": round(baseline, 2),
                    "delta_db": round(delta, 2),
                },
            })
        elif delta <= -12.0 and rms_dbfs > -55.0:
            confidence = min(0.70, 0.42 + (abs(delta) - 12.0) * 0.018)
            events.append({
                "event_type": "energy_drop",
                "start_time": round(start, 3),
                "end_time": round(end, 3),
                "confidence": round(max(0.42, confidence), 3),
                "provenance": "signal_heuristic",
                "detector": "rms_window_heuristic_v1",
                "features": {
                    "rms_dbfs": round(rms_dbfs, 2),
                    "peak_dbfs": round(peak_dbfs, 2),
                    "baseline_rms_dbfs": round(baseline, 2),
                    "delta_db": round(delta, 2),
                },
            })

    if silence_start is not None:
        duration = (len(rows) - silence_start) * step
        if duration >= 1.0:
            events.append({
                "event_type": "near_silence",
                "start_time": round(silence_start * step, 3),
                "end_time": round(len(rows) * step, 3),
                "confidence": round(min(0.62, 0.42 + min(0.20, duration / 20.0)), 3),
                "provenance": "signal_heuristic",
                "detector": "rms_window_heuristic_v1",
                "features": {"min_rms_dbfs": round(min(row["rms_dbfs"] for row in rows[silence_start:]), 2)},
            })

    merged = _merge_adjacent(events, gap=step * 0.55)
    limit = max(0, int(max_events))
    if len(merged) > limit:
        # Retain the strongest signals, then restore source-time order.
        merged = sorted(merged, key=lambda item: float(item["confidence"]), reverse=True)[:limit]
        merged.sort(key=lambda item: float(item["start_time"]))
    return merged


def analyze_audio_events(
    input_path: str | Path,
    *,
    cache_path: str | Path | None = None,
    window_seconds: float = 0.5,
    max_events: int = 120,
) -> list[dict[str, Any]]:
    """Decode audio as a bounded PCM stream and return cached heuristic events.

    Missing FFmpeg/audio or decoder errors fail soft with an empty list. This is
    an optional ranking signal; it must never prevent a usable video from being
    processed.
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
    samples_per_window = max(800, int(_SAMPLE_RATE * max(0.1, float(window_seconds))))
    bytes_per_window = samples_per_window * 2
    levels: list[tuple[float, float]] = []
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-v", "error", "-i", str(Path(input_path)),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(_SAMPLE_RATE),
                "-f", "s16le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert process.stdout is not None
        index = 0
        while True:
            raw = _read_exact_or_eof(process.stdout, bytes_per_window)
            if not raw:
                break
            level = _window_levels(raw)
            if level:
                levels.append(level)
                index += 1
        process.stdout.close()
        return_code = process.wait(timeout=30)
        if return_code != 0:
            _LOG.warning("Audio event extraction failed with FFmpeg exit code %s", return_code)
            return []
    except Exception as exc:
        _LOG.warning("Optional audio event extraction skipped: %s", str(exc)[:240])
        if process is not None:
            try:
                process.kill()
                process.wait(timeout=5)
            except Exception:
                pass
        return []

    events = events_from_levels(levels, window_seconds=samples_per_window / _SAMPLE_RATE, max_events=max_events)
    if cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temp = cache.with_suffix(cache.suffix + ".tmp")
            temp.write_text(json.dumps({"version": _VERSION, "events": events}, ensure_ascii=False), encoding="utf-8")
            temp.replace(cache)
        except Exception as exc:
            _LOG.debug("Could not cache audio event analysis: %s", exc)
    return events
