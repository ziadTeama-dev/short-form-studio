"""CaptionEngine — the public entry point for the caption pipeline.

    CaptionEngine
        -> WordTimestampProcessor   (transcript -> clean, timed Word objects)
        -> CaptionSegmenter         (Word objects -> CaptionCards)
        -> EmphasisDetector         (per-word semantic emphasis flags)
        -> CaptionLayoutEngine      (CaptionCard -> wrapped lines + safe-zone position)
        -> CaptionStyleEngine       (CaptionConfig -> ASS style + per-word overrides)
        -> CaptionAnimator          (pop-in transform for the active word)
        -> CaptionRenderer          (everything above -> ASS Dialogue events)

Each stage is a small, independently testable class (see the sibling
modules); this file just wires them together and emits a complete ASS
document string that the existing FFmpeg `subtitles` filter can burn in
exactly the way the legacy renderer already did — no new rendering backend,
no new runtime dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import CaptionConfig, build_config, resolve_style_name
from .emphasis import EmphasisDetector
from .layout_engine import CaptionLayoutEngine
from .renderer import CaptionRenderer, RenderResult
from .segmenter import CaptionCard, CaptionSegmenter
from .style_engine import CaptionStyleEngine
from .word_timestamps import Word, WordTimestampProcessor

_ASS_HEADER = [
    "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920",
    "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
]
_STYLES_HEADER = [
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
    "Alignment, MarginL, MarginR, MarginV, Encoding",
]
_EVENTS_HEADER = ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

_DEBUG_STYLE = "Style: Debug,DejaVu Sans Mono,28,&H0000FFFF&,&H0000FFFF&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,1,0,7,20,20,20,1"


@dataclass
class CaptionBuildResult:
    ass_text: str
    cards: list[CaptionCard]
    word_count: int
    estimated_word_count: int
    debug_events: list[Any]


class CaptionEngine:
    def __init__(self, config: CaptionConfig):
        self.config = config
        self._word_processor = WordTimestampProcessor()
        self._segmenter = CaptionSegmenter(
            max_words_per_card=self._max_words_per_card(config),
            max_chars_per_card=config.max_chars_per_line * config.max_lines,
            pause_break_seconds=config.pause_break_seconds,
            reading_speed_wpm=config.reading_speed_wpm,
        )
        self._emphasis = EmphasisDetector(config.emphasis_enabled, config.emphasis_include_profanity)
        self._layout_engine = CaptionLayoutEngine(config)
        self._style_engine = CaptionStyleEngine(config)
        self._renderer = CaptionRenderer(config, self._style_engine, self._layout_engine, self._emphasis)

    @staticmethod
    def _max_words_per_card(config: CaptionConfig) -> int:
        from .config import LAYOUT_SINGLE_WORD, LAYOUT_CENTERED_WORD_POP

        if config.layout == LAYOUT_SINGLE_WORD:
            return 1
        if config.layout == LAYOUT_CENTERED_WORD_POP:
            # Progressive reveal can comfortably hold a full natural phrase
            # since only one new word is ever added to the screen at a time.
            return max(config.max_words_per_line * config.max_lines, 8)
        return max(1, config.max_words_per_line * config.max_lines)

    def words_from_transcript(
        self, transcript: list[dict[str, Any]] | None, clip_start: float, clip_end: float
    ) -> list[Word]:
        return self._word_processor.process(transcript, clip_start, clip_end)

    def build(
        self,
        transcript: list[dict[str, Any]] | None,
        clip_start: float,
        clip_end: float,
        platform_margin_v: int | None = None,
    ) -> CaptionBuildResult:
        words = self.words_from_transcript(transcript, clip_start, clip_end)
        cards = self._segmenter.segment(words)
        render_result: RenderResult = self._renderer.render(cards, clip_start, clip_end, platform_margin_v)

        ass_text = self._assemble_document(render_result)
        estimated = sum(1 for w in words if w.estimated)
        return CaptionBuildResult(
            ass_text=ass_text,
            cards=cards,
            word_count=len(words),
            estimated_word_count=estimated,
            debug_events=render_result.debug_events,
        )

    def _assemble_document(self, render_result: RenderResult) -> str:
        lines: list[str] = list(_ASS_HEADER)
        lines.extend(_STYLES_HEADER)
        lines.append(self._style_engine.base_style_line("Default"))
        if self.config.debug:
            lines.append(_DEBUG_STYLE)
        lines.extend(_EVENTS_HEADER)
        lines.extend(render_result.dialogue_lines)
        if self.config.debug:
            lines.extend(self._debug_dialogue_lines(render_result))
        return "\n".join(lines)

    def _debug_dialogue_lines(self, render_result: RenderResult) -> list[str]:
        from .renderer import _fmt_ass_time  # local import keeps renderer self-contained

        out = []
        for ev in render_result.debug_events:
            text = (
                f"word='{ev.word}' [{ev.word_start:.2f}-{ev.word_end:.2f}] "
                f"active={ev.is_active} emphasis={ev.is_emphasis} layout={ev.layout}"
            )
            out.append(
                f"Dialogue: 1,{_fmt_ass_time(ev.event_start)},{_fmt_ass_time(ev.event_end)},Debug,,0,0,0,,{text}"
            )
        return out


def build_caption_ass(
    transcript: list[dict[str, Any]] | None,
    clip_start: float,
    clip_end: float,
    *,
    preset: str | None = None,
    theme: str | None = None,
    layout: str | None = None,
    style: str | None = None,
    platform_margin_v: int | None = None,
    **overrides: Any,
) -> CaptionBuildResult:
    """One-call convenience wrapper.

    `style` accepts any legacy style name ("bold"/"highlight"/"minimal"/
    "elegant"), a preset name ("viral"/"clean"/"podcast"/"cinematic"/
    "high_energy"), or a theme name ("viral_yellow"/...) and is resolved via
    `resolve_style_name`; explicit `preset`/`theme`/`layout` take precedence
    over whatever `style` implies. Any other `CaptionConfig` field can be
    passed as a keyword override (e.g. `font_size=64`, `emphasis_enabled=False`).
    """
    style_kwargs: dict[str, Any] = {}
    if style:
        style_kwargs.update(resolve_style_name(style))
    if preset is not None:
        style_kwargs["preset"] = preset
    if theme is not None:
        style_kwargs["theme"] = theme
    if layout is not None:
        style_kwargs["layout"] = layout

    config = build_config(**style_kwargs, **overrides)
    engine = CaptionEngine(config)
    return engine.build(transcript, clip_start, clip_end, platform_margin_v)
