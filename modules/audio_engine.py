"""Audio intelligence: loudness normalization and dead-air jump-cuts.

Two independent, opt-outable upgrades over the v27 pipeline:

1. ``loudnorm_filter`` — every rendered clip is loudness-normalized to a
   broadcast-style streaming target (EBU R128) so a quiet source clip and a
   loud source clip land at a comparable perceived volume instead of forcing
   the viewer to reach for the volume knob. Single-pass mode is used
   deliberately: two-pass loudnorm is a little more accurate but requires a
   full extra decode of every candidate purely to *measure* loudness, which
   roughly doubles render time for a benefit that is inaudible on short-form
   clips. This is a considered trade-off, not an oversight.

2. ``detect_internal_silences`` / ``plan_jump_cuts`` — most raw podcast/
   interview footage has dead air: "umm", breathing pauses, someone waiting
   for a guest to finish. Editors on shows like Opus Clip / Descript tighten
   this by cutting long internal pauses. This module only *plans* the cut
   list (pure, unit-testable); the rendering side (``video_processor``)
   turns the plan into an ffmpeg ``select``/``aselect`` filter pair.

All pure-Python functions here (``plan_jump_cuts``, ``build_select_expr``,
``loudnorm_filter``) take no I/O and are fully covered by
``tests/test_audio_engine.py`` without needing ffmpeg installed. Only
``detect_internal_silences`` shells out (to ffmpeg's ``silencedetect``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .ffmpeg_utils import find_ffmpeg, run_command

# Streaming-platform loudness target. -14 LUFS integrated matches what
# TikTok/YouTube/Instagram already normalize incoming audio toward, so
# clips arrive close to their final playback loudness instead of being
# turned down again by the platform (which can also flatten dynamics).
DEFAULT_TARGET_LUFS = -14.0
DEFAULT_TARGET_TP = -1.5
DEFAULT_TARGET_LRA = 11.0

# Only cut an internal pause if it is at least this long. Shorter gaps are
# normal speech cadence, not dead air, and cutting them reads as jittery.
DEFAULT_MIN_GAP_TO_CUT = 1.2
# Leave a small pad of silence on each side of a cut so it reads as a clean
# edit rather than a mid-breath jump.
DEFAULT_CUT_PAD = 0.12
# Never leave a kept segment shorter than this; a sliver of speech between
# two long pauses is usually noise, not content worth a full frame reset.
DEFAULT_MIN_SEGMENT = 0.35


def loudnorm_filter(
    target_lufs: float = DEFAULT_TARGET_LUFS,
    target_tp: float = DEFAULT_TARGET_TP,
    target_lra: float = DEFAULT_TARGET_LRA,
) -> str:
    """Return an ffmpeg ``loudnorm`` filter expression (single-pass)."""
    return f"loudnorm=I={target_lufs:g}:TP={target_tp:g}:LRA={target_lra:g}"


def clean_audio_filter(highpass_hz: int = 80, noise_floor_db: float = -25.0) -> str:
    """Return an ffmpeg filter expression for optional, opt-in audio cleanup.

    Two filters, chained deliberately in this order:
        1. ``highpass`` at ~80Hz — removes mic rumble, handling noise, and
           HVAC/room hum. There is essentially no meaningful vocal content
           below 80Hz, so this is low-risk even on already-clean audio.
        2. ``afftdn`` (FFT denoiser) — reduces steady background noise
           (room tone, fan noise, low-quality mic hiss). This one is more
           opinionated than the highpass: overly aggressive denoising can
           introduce a "underwater"/robotic artifact on speech, which is
           exactly why this whole feature is opt-in rather than always-on
           like loudness normalization.

    Deliberately NOT included here (kept simple, single well-tested
    combination): de-essing. Sibilance harshness varies enough by
    mic/voice that a blanket de-esser is as likely to dull real detail as
    to fix a problem; a creator who needs that can still add ffmpeg's own
    ``deesser`` filter manually.
    """
    return f"highpass=f={int(highpass_hz)},afftdn=nf={noise_floor_db:g}"


@dataclass(frozen=True)
class SilenceWindow:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def detect_internal_silences(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    *,
    noise_db: float = -35.0,
    min_silence: float = 0.30,
    timeout: int = 120,
) -> list[SilenceWindow]:
    """Return every silence window inside [start_time, end_time), clip-relative.

    Unlike ``video_processor.analyze_audio`` (which only reports
    leading/trailing silence for boundary trimming), this returns the full
    list so a caller can decide which *internal* gaps are worth cutting.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return []
    duration = max(0.1, float(end_time) - float(start_time))
    result = run_command(
        [
            ffmpeg, "-hide_banner", "-ss", f"{start_time:.3f}", "-t", f"{duration:.3f}",
            "-i", str(input_path), "-af", f"silencedetect=noise={noise_db:g}dB:d={min_silence:.3f}",
            "-f", "null", "-",
        ],
        timeout=timeout,
    )
    text = result.stderr or ""
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?[0-9.]+)", text)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", text)]
    windows: list[SilenceWindow] = []
    for s, e in zip(starts, ends):
        s = max(0.0, min(duration, s))
        e = max(0.0, min(duration, e))
        if e > s:
            windows.append(SilenceWindow(s, e))
    # An unterminated trailing silence (stream ended while still silent)
    # never reaches this loop via zip() if starts has one extra entry.
    if len(starts) > len(ends):
        s = max(0.0, min(duration, starts[-1]))
        if duration > s:
            windows.append(SilenceWindow(s, duration))
    return windows


def plan_jump_cuts(
    duration: float,
    silences: list[SilenceWindow] | list[tuple[float, float]],
    *,
    min_gap_to_cut: float = DEFAULT_MIN_GAP_TO_CUT,
    pad: float = DEFAULT_CUT_PAD,
    min_segment: float = DEFAULT_MIN_SEGMENT,
    protect_start: float = 0.0,
    protect_end: float = 0.0,
) -> list[tuple[float, float]]:
    """Turn a list of internal silence windows into a list of segments to KEEP.

    Pure function — no ffmpeg calls — so it is trivially unit-testable.

    - Silences shorter than ``min_gap_to_cut`` are left alone (normal cadence).
    - Each cut leaves ``pad`` seconds of the silence on both sides so the edit
      doesn't land mid-breath.
    - ``protect_start``/``protect_end`` exclude a leading/trailing window from
      being cut at all (leading/trailing silence is already handled by
      ``refine_audio_boundaries``; this function should only ever remove
      *internal* dead air).
    - Segments shorter than ``min_segment`` after trimming are dropped.
    - Always returns at least one segment (falls back to the full clip) so a
      caller can never end up with an empty edit list.
    """
    duration = max(0.0, float(duration))
    if duration <= 0:
        return [(0.0, 0.0)]

    protect_start = max(0.0, float(protect_start))
    protect_end = max(0.0, float(protect_end))
    lo_bound = protect_start
    hi_bound = max(lo_bound, duration - protect_end)

    windows = [
        SilenceWindow(float(w[0]), float(w[1])) if not isinstance(w, SilenceWindow) else w
        for w in silences
    ]
    cuts = sorted(
        (w for w in windows if w.duration >= min_gap_to_cut and w.start > lo_bound and w.end < hi_bound),
        key=lambda w: w.start,
    )

    segments: list[tuple[float, float]] = []
    cursor = 0.0
    for window in cuts:
        cut_start = max(cursor, window.start + pad)
        cut_end = min(duration, window.end - pad)
        if cut_end <= cut_start:
            # Padding ate the whole gap (a borderline-length silence); skip
            # this cut rather than emit a zero/negative-length keep segment.
            continue
        if cut_start - cursor >= min_segment:
            segments.append((round(cursor, 3), round(cut_start, 3)))
        cursor = max(cursor, cut_end)

    if duration - cursor >= min_segment or not segments:
        segments.append((round(cursor, 3), round(duration, 3)))

    return segments or [(0.0, round(duration, 3))]


def build_select_expr(segments: list[tuple[float, float]]) -> str:
    """Build an ffmpeg ``between(t,a,b)+between(t,a2,b2)+...`` OR-expression."""
    if not segments:
        return "1"
    parts = [f"between(t\\,{a:.3f}\\,{b:.3f})" for a, b in segments if b > a]
    return "+".join(parts) if parts else "1"


def kept_duration(segments: list[tuple[float, float]]) -> float:
    return sum(max(0.0, b - a) for a, b in segments)


def removed_duration(original_duration: float, segments: list[tuple[float, float]]) -> float:
    return max(0.0, float(original_duration) - kept_duration(segments))
