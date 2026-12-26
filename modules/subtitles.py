"""Standard SRT/VTT sidecar caption export.

Burned-in captions (``modules.captions``) are great for TikTok/Reels/Shorts,
but platforms like YouTube and LinkedIn reward (and some require) a real
separate caption track: it's indexable, translatable, screen-reader
friendly, and lets the viewer turn captions off. This module reuses the
*exact* same word-timing/segmentation pipeline the burned-in engine uses
(``WordTimestampProcessor`` + ``CaptionSegmenter``) so the sidecar file
always agrees with what's on screen, instead of re-deriving timing with
separate logic that could drift.

Everything here is a pure function over a transcript + a time window: no
ffmpeg, no filesystem writes required to compute the text, which makes it
fully unit-testable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .captions.segmenter import CaptionCard, CaptionSegmenter
from .captions.word_timestamps import WordTimestampProcessor


def _format_timestamp(seconds: float, *, decimal_sep: str) -> str:
    total_ms = max(0, round(float(seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_sep}{ms:03d}"


def format_srt_timestamp(seconds: float) -> str:
    return _format_timestamp(seconds, decimal_sep=",")


def format_vtt_timestamp(seconds: float) -> str:
    return _format_timestamp(seconds, decimal_sep=".")


def build_caption_cards(
    transcript: list[dict[str, Any]] | None,
    clip_start: float,
    clip_end: float,
    *,
    max_words_per_card: int = 10,
    max_chars_per_card: int = 64,
    pause_break_seconds: float = 0.45,
) -> list[CaptionCard]:
    """Segment a transcript into on-screen cards for the [clip_start, clip_end) window.

    Cards carry absolute (source-timeline) word timestamps; shift them by
    ``clip_start`` when rendering, since the exported clip's own timeline
    starts at 0.
    """
    words = WordTimestampProcessor().process(transcript, clip_start, clip_end)
    if not words:
        return []
    segmenter = CaptionSegmenter(
        max_words_per_card=max_words_per_card,
        max_chars_per_card=max_chars_per_card,
        pause_break_seconds=pause_break_seconds,
    )
    return segmenter.segment(words)


def _cards_to_cues(
    cards: list[CaptionCard], clip_start: float, clip_end: float
) -> list[tuple[float, float, str]]:
    clip_duration = max(0.1, float(clip_end) - float(clip_start))
    cues: list[tuple[float, float, str]] = []
    for card in cards:
        start = max(0.0, card.start - clip_start)
        end = min(clip_duration, max(start + 0.05, card.end - clip_start))
        text = card.text.strip()
        if text and end > start:
            cues.append((start, end, text))
    return cues


def transcript_to_srt(
    transcript: list[dict[str, Any]] | None,
    clip_start: float,
    clip_end: float,
    **segmenter_kwargs: Any,
) -> str:
    """Render an SRT document, clip-relative (0-based), for [clip_start, clip_end)."""
    cards = build_caption_cards(transcript, clip_start, clip_end, **segmenter_kwargs)
    cues = _cards_to_cues(cards, clip_start, clip_end)
    lines: list[str] = []
    for i, (start, end, text) in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


def transcript_to_vtt(
    transcript: list[dict[str, Any]] | None,
    clip_start: float,
    clip_end: float,
    **segmenter_kwargs: Any,
) -> str:
    """Render a WebVTT document, clip-relative (0-based), for [clip_start, clip_end)."""
    cards = build_caption_cards(transcript, clip_start, clip_end, **segmenter_kwargs)
    cues = _cards_to_cues(cards, clip_start, clip_end)
    lines: list[str] = ["WEBVTT", ""]
    for start, end, text in cues:
        lines.append(f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_sidecar_captions(
    transcript: list[dict[str, Any]] | None,
    clip_start: float,
    clip_end: float,
    output_base_path: str | Path,
    *,
    formats: tuple[str, ...] = ("srt", "vtt"),
    **segmenter_kwargs: Any,
) -> dict[str, str]:
    """Write sidecar caption file(s) next to a rendered clip.

    ``output_base_path`` is the clip's own output path (e.g. .../clip_01.mp4);
    sidecars are written alongside it with the same stem. Returns a dict of
    format -> written path. Silently skips formats with no caption text
    (e.g. a transcript that didn't cover this window) rather than writing an
    empty/near-empty file.
    """
    base = Path(output_base_path)
    written: dict[str, str] = {}
    if "srt" in formats:
        srt_text = transcript_to_srt(transcript, clip_start, clip_end, **segmenter_kwargs)
        if srt_text.strip():
            srt_path = base.with_suffix(".srt")
            srt_path.write_text(srt_text, encoding="utf-8")
            written["srt"] = str(srt_path)
    if "vtt" in formats:
        vtt_text = transcript_to_vtt(transcript, clip_start, clip_end, **segmenter_kwargs)
        if vtt_text.strip() != "WEBVTT":
            vtt_path = base.with_suffix(".vtt")
            vtt_path.write_text(vtt_text, encoding="utf-8")
            written["vtt"] = str(vtt_path)
    return written
