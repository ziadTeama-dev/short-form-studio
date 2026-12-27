"""Small, bounded waveform-envelope extraction for timeline review.

This module returns visualization data only. It does not detect speech,
transcribe audio, or infer emotions from amplitude.
"""
from __future__ import annotations

from array import array
import math
from pathlib import Path
import sys
import subprocess

from .ffmpeg_utils import find_ffmpeg


class WaveformError(RuntimeError):
    """Raised when a reliable waveform preview cannot be extracted."""


def extract_waveform_envelope(
    media_path: str | Path,
    start_time: float,
    end_time: float,
    *,
    samples_per_second: int = 8,
    sample_rate: int = 8000,
    timeout_seconds: int = 30,
) -> list[dict[str, float]]:
    """Decode a short interval into relative RMS amplitude bins.

    The decoded raw PCM payload is bounded to at most 180 seconds at 8 kHz
    mono. The result is normalized for display; values are not calibrated
    loudness measurements and must not be interpreted semantically.
    """
    try:
        start = float(start_time)
        end = float(end_time)
        rate = int(samples_per_second)
        pcm_rate = int(sample_rate)
    except (TypeError, ValueError) as exc:
        raise WaveformError("Waveform boundaries and rates must be numeric") from exc
    duration = end - start
    if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and duration > 0):
        raise WaveformError("Waveform interval must have finite, non-negative, increasing boundaries")
    if duration > 180:
        raise WaveformError("Waveform preview is limited to 180 seconds per request")
    if not 1 <= rate <= 30:
        raise WaveformError("samples_per_second must be between 1 and 30")
    if not 1000 <= pcm_rate <= 48000:
        raise WaveformError("sample_rate must be between 1000 and 48000 Hz")
    source = Path(media_path).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise WaveformError("The source media file is missing or empty")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise WaveformError("FFmpeg was not found; install FFmpeg to display the waveform")

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{start:.4f}",
        "-t", f"{duration:.4f}", "-i", str(source), "-vn", "-ac", "1",
        "-ar", str(pcm_rate), "-f", "s16le", "pipe:1",
    ]
    try:
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=max(1, int(timeout_seconds)), check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise WaveformError("FFmpeg timed out while extracting the waveform preview") from exc
    except OSError as exc:
        raise WaveformError(f"Could not start FFmpeg: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", errors="replace").strip()
        raise WaveformError(f"FFmpeg could not decode the audio interval: {detail[-400:]}")
    pcm = result.stdout or b""
    if len(pcm) < 2:
        raise WaveformError("No decodable audio was found in this interval")
    if len(pcm) % 2:
        pcm = pcm[:-1]
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        raise WaveformError("No decodable audio was found in this interval")

    samples_per_bin = max(1, int(round(pcm_rate / rate)))
    values: list[tuple[float, float]] = []
    max_rms = 0.0
    for offset in range(0, len(samples), samples_per_bin):
        chunk = samples[offset:offset + samples_per_bin]
        if not chunk:
            continue
        squared = 0.0
        for value in chunk:
            squared += float(value) * float(value)
        rms = math.sqrt(squared / len(chunk)) / 32768.0
        bin_time = start + offset / pcm_rate
        values.append((bin_time, rms))
        max_rms = max(max_rms, rms)

    if not values:
        raise WaveformError("No waveform bins could be calculated")
    divisor = max_rms if max_rms > 1e-8 else 1.0
    return [
        {"source_time": round(timestamp, 3), "relative_rms": round(max(0.0, min(1.0, rms / divisor)), 4)}
        for timestamp, rms in values
    ]
