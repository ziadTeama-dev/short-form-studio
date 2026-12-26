"""Automatic quality gates for rendered short-form clips."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ffmpeg_utils import find_ffmpeg, probe_media, run_command, validate_media_file


class QualityCheckError(RuntimeError):
    """Raised when a final clip fails a hard quality requirement."""


def _evaluate_visual_samples(samples: list[tuple[float, float, float, float | None]]) -> list[str]:
    """Return soft warnings for sampled (time, mean luma, contrast, MAD) rows.

    ``MAD`` is mean absolute difference from the previous one-second sample.
    Heuristics are intentionally warnings only: a static shot can be editorially
    valid, so ambiguous freezes never cause an automatic rejection.
    """
    warnings: list[str] = []
    dark_run: list[float] = []
    for timestamp, brightness, contrast, _difference in samples:
        if brightness < 4.5 and contrast < 4.0:
            dark_run.append(timestamp)
        else:
            if len(dark_run) >= 2:
                warnings.append(f"Near-black/blank frames sampled around {dark_run[0]:.1f}–{dark_run[-1]:.1f}s (heuristic warning).")
            dark_run = []
    if len(dark_run) >= 2:
        warnings.append(f"Near-black/blank frames sampled around {dark_run[0]:.1f}–{dark_run[-1]:.1f}s (heuristic warning).")

    flat_run: list[float] = []
    for timestamp, _brightness, _contrast, difference in samples:
        if difference is not None and difference < 0.18:
            flat_run.append(timestamp)
        else:
            if len(flat_run) >= 4:
                warnings.append(f"Visually near-identical samples for about {len(flat_run)}s from {flat_run[0]:.1f}s; verify no frozen/stalled video (low-confidence heuristic).")
            flat_run = []
    if len(flat_run) >= 4:
        warnings.append(f"Visually near-identical samples for about {len(flat_run)}s from {flat_run[0]:.1f}s; verify no frozen/stalled video (low-confidence heuristic).")
    return warnings


def _sample_visual_signals(path: Path, duration: float, *, max_samples: int = 90) -> list[tuple[float, float, float, float | None]]:
    """Sample at most 1 frame per second and downscale before comparison."""
    cap = cv2.VideoCapture(str(path))
    samples: list[tuple[float, float, float, float | None]] = []
    try:
        if not cap.isOpened():
            return []
        count = max(1, min(max_samples, int(math.ceil(max(0.0, duration)))))
        previous: np.ndarray | None = None
        for index in range(count):
            timestamp = min(max(0.0, duration - 0.05), float(index))
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            difference = None if previous is None else float(np.mean(cv2.absdiff(gray, previous)))
            samples.append((timestamp, brightness, contrast, difference))
            previous = gray
    except Exception:
        return []
    finally:
        cap.release()
    return samples


def _audio_warnings(path: Path, duration: float) -> list[str]:
    """Run a bounded, fail-soft audio scan for prolonged silence and clipping."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return []
    try:
        result = run_command(
            [
                ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
                "-af", "silencedetect=noise=-50dB:d=2.0,volumedetect",
                "-vn", "-sn", "-dn", "-f", "null", "-",
            ],
            timeout=45,
        )
    except Exception:
        return []
    output = (result.stderr or "") + "\n" + (result.stdout or "")
    warnings: list[str] = []
    starts = [float(value) for value in re.findall(r"silence_start:\s*(-?\d+(?:\.\d+)?)", output)]
    ends = [float(value) for value in re.findall(r"silence_end:\s*(-?\d+(?:\.\d+)?)", output)]
    durations = [float(value) for value in re.findall(r"silence_duration:\s*(\d+(?:\.\d+)?)", output)]
    if any(value >= 2.0 for value in durations):
        longest = max(durations)
        warnings.append(f"Audio contains a detected silence of at least {longest:.1f}s (threshold -50 dB; check pauses intentionally).")
    if starts and min(starts) <= 0.15:
        warnings.append("Audio starts with detected near-silence; verify the opening is intentional.")
    if ends and duration - max(ends) <= 0.15 and (duration - max(ends)) >= 0:
        warnings.append("Audio ends with detected near-silence; verify the cutoff is intentional.")
    maximum = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", output)
    if maximum and float(maximum.group(1)) >= -0.1:
        warnings.append("Audio peak is at or near 0 dBFS; listen for clipping/distortion.")
    return warnings


def inspect_post_render_quality(path: str | Path, duration: float) -> dict[str, Any]:
    """Return advisory QC warnings; media validity checks remain hard gates."""
    file_path = Path(path)
    warnings: list[str] = []
    visual_samples = _sample_visual_signals(file_path, duration)
    if visual_samples:
        warnings.extend(_evaluate_visual_samples(visual_samples))
    warnings.extend(_audio_warnings(file_path, duration))
    return {
        "status": "warning" if warnings else "passed_or_no_signal",
        "warnings": warnings,
        # The current scan does not perform validated automatic repairs.
        # Keep advisory findings in human review rather than implying a repair
        # happened or treating ambiguous silence/static shots as hard failures.
        "hard_failures": [],
        "repair_suggestions": [],
        "human_review_warnings": list(warnings),
        "checks": {
            "technical_media_validation": "not_checked_by_advisory_scan",
            "sampled_black_or_blank_frames": "checked" if visual_samples else "unavailable",
            "sampled_stalled_visuals": "checked" if visual_samples else "unavailable",
            # The scan is bounded and fail-soft; "attempted" avoids implying
            # that an empty warning list proves the audio was fully checked.
            "prolonged_silence_or_audio_peaks": "attempted" if find_ffmpeg() else "unavailable",
        },
        "note": "Heuristic warnings are advisory; no warning means no issue was detected by these limited checks, not proof of editorial correctness.",
    }


def validate_rendered_clip(
    path: str | Path,
    *,
    min_duration: float,
    max_duration: float,
    expected_width: int,
    expected_height: int,
    require_audio: bool = True,
) -> dict[str, Any]:
    file_path = Path(path)
    meta = validate_media_file(file_path, require_audio=require_audio)

    if not (min_duration <= meta["duration"] <= max_duration):
        raise QualityCheckError(
            f"Rendered duration {meta['duration']:.2f}s is outside "
            f"{min_duration:.2f}–{max_duration:.2f}s."
        )
    if meta["width"] != expected_width or meta["height"] != expected_height:
        raise QualityCheckError(
            f"Unexpected output dimensions: {meta['width']}x{meta['height']} "
            f"(expected {expected_width}x{expected_height})."
        )
    if meta["duration"] <= 0 or not math.isfinite(meta["duration"]):
        raise QualityCheckError("Rendered video has an invalid duration.")

    # Probe once more to ensure the container remains readable after encode.
    probe_media(file_path)
    meta["qc"] = inspect_post_render_quality(file_path, float(meta["duration"]))
    # The strict media checks above have now passed; keep that separate from
    # bounded heuristic checks whose lack of warnings is not proof of quality.
    meta["qc"]["checks"]["technical_media_validation"] = "passed"
    return meta
