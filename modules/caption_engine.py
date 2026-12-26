"""Backward-compatible facade for the premium caption engine."""
from __future__ import annotations
from typing import Any, Sequence
from pathlib import Path

from modules.captions import *  # noqa: F401,F403
from modules.captions import PRESETS as _PRESETS, CaptionConfig as _CaptionConfig, build_config as _build_config
from modules.captions.selection import resolve_caption_selection
from modules.captions.engine import build_caption_ass as _build_caption_ass


def caption_config_for_preset(preset: str, **overrides: Any) -> _CaptionConfig:
    """Legacy compatibility helper mapped to the new configuration builder."""
    return _build_config(preset=str(preset or "viral"), **{k: v for k, v in overrides.items() if v is not None})


def render_events_from_transcript(
    transcript: Sequence[dict[str, Any]] | None, config: _CaptionConfig
) -> tuple[list[tuple[float, float, str]], str, list[Any]]:
    """Legacy event API adapter backed by the premium engine."""
    if not transcript:
        return [], "estimated", []
    starts, ends = [], []
    for entry in transcript:
        try:
            starts.append(float(entry.get("start", 0.0)))
            ends.append(float(entry.get("start", 0.0)) + float(entry.get("duration", 0.0)))
        except (TypeError, ValueError):
            continue
    clip_start = min(starts) if starts else 0.0
    clip_end = max(ends) if ends else clip_start + 1.0
    result = _build_caption_ass(list(transcript), clip_start, clip_end,
                                preset=config.preset, theme=config.theme,
                                layout=config.layout, language=config.language,
                                debug=config.debug, width=config.width, height=config.height,
                                max_words_per_line=config.max_words_per_line,
                                max_lines=config.max_lines,
                                max_chars_per_line=config.max_chars_per_line,
                                safe_margin_bottom=config.safe_margin_bottom)
    estimated = result.estimated_word_count > 0
    # Reconstruct coarse events from card/word timing for legacy consumers.
    events: list[tuple[float, float, str]] = []
    for card in result.cards:
        if not card.words:
            continue
        events.append((card.words[0].start, card.words[-1].end, card.text))
    return events, ("estimated" if estimated else "accurate"), result.cards


def write_ass(path: str | Path, events: list[tuple[float, float, str]], config: _CaptionConfig) -> None:
    """Legacy writer adapter; creates an ASS document using premium defaults."""
    if events:
        transcript = [{"start": a, "duration": max(0.02, b-a), "text": text} for a, b, text in events]
    else:
        transcript = []
    result = _build_caption_ass(transcript, 0.0, max([b for _, b, _ in events], default=0.1),
                                preset=config.preset, theme=config.theme, layout=config.layout,
                                language=config.language, debug=config.debug,
                                width=config.width, height=config.height,
                                max_words_per_line=config.max_words_per_line,
                                max_lines=config.max_lines,
                                max_chars_per_line=config.max_chars_per_line,
                                safe_margin_bottom=config.safe_margin_bottom)
    Path(path).write_text(result.ass_text, encoding="utf-8-sig")
