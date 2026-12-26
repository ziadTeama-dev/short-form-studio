"""CaptionRenderer — the last stage: CaptionCards -> ASS Dialogue events.

Core technique: for the layouts that keep multiple words visible at once
(HIGHLIGHT_PHRASE, ROLLING_WORDS, CENTERED_WORD_POP) we emit one Dialogue
sub-event per *active word window* — i.e. a new event begins at the exact
moment each word starts being spoken and ends when the next word starts.
Because an ASS `\\t(t1,t2,...)` transform's timing is relative to its own
event's start, this makes the pop-in animation trivially line up with real
word timestamps: t=0 in the transform IS the word's start time.

Per layout:
    HIGHLIGHT_PHRASE  — full card text always visible; the active word gets
                         the theme's active color + pop; other visible words
                         use their static normal/emphasis color.
    ROLLING_WORDS     — full (small) card text visible; the newly active
                         word only gets the pop-in motion, no color change
                         (emphasis coloring still applies, independent of
                         which word is currently active).
    SINGLE_WORD        — only the active word itself is on screen at all,
                         large and centered, with pop + active color.
    CENTERED_WORD_POP  — progressive reveal: card text builds up word by
                         word as it's spoken; the newest word pops in with
                         the active color, already-revealed words settle to
                         their normal/emphasis resting style.
    STATIC_SENTENCE    — full card text visible for the card's whole
                         on-screen duration as ONE static event (no
                         per-word sub-events at all): every word renders in
                         the theme's plain text_color, no pop, no active-word
                         highlight. Emphasis coloring still applies if
                         `emphasis_enabled` is on. This is the only layout
                         with no per-word animation whatsoever.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .animator import pop_transform_tag, static_scale_tag
from .config import (
    CaptionConfig,
    LAYOUT_CENTERED_WORD_POP,
    LAYOUT_HIGHLIGHT_PHRASE,
    LAYOUT_ROLLING_WORDS,
    LAYOUT_SINGLE_WORD,
    LAYOUT_STATIC_SENTENCE,
)
from .emphasis import EmphasisDetector
from .layout_engine import CaptionLayoutEngine
from .segmenter import CaptionCard
from .style_engine import CaptionStyleEngine, WordState
from .word_timestamps import Word

_MIN_EVENT_DURATION = 0.02


def _fmt_ass_time(seconds: float) -> str:
    # ASS uses centiseconds. Round the *total* time first so carries across
    # 59.99 -> 60.00 and 3599.99 -> 3600.00 normalize correctly.
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    total_seconds, cs = divmod(total_cs, 100)
    h, rem = divmod(total_seconds, 3600)
    m, s_int = divmod(rem, 60)
    return f"{h}:{m:02d}:{s_int:02d}.{cs:02d}"


def _escape_word(text: str, uppercase: bool) -> str:
    value = text.upper() if uppercase else text
    return value.replace("{", "\\{").replace("}", "\\}")


@dataclass
class DebugEvent:
    """Introspection record for a single rendered sub-event (spec section 17)."""

    word: str
    word_start: float
    word_end: float
    event_start: float
    event_end: float
    is_active: bool
    is_emphasis: bool
    layout: str


@dataclass
class RenderResult:
    dialogue_lines: list[str] = field(default_factory=list)
    debug_events: list[DebugEvent] = field(default_factory=list)


class CaptionRenderer:
    def __init__(
        self,
        config: CaptionConfig,
        style_engine: CaptionStyleEngine,
        layout_engine: CaptionLayoutEngine,
        emphasis_detector: EmphasisDetector,
    ):
        self.config = config
        self.style_engine = style_engine
        self.layout_engine = layout_engine
        self.emphasis = emphasis_detector

    def render(
        self,
        cards: list[CaptionCard],
        clip_start: float,
        clip_end: float,
        platform_margin_v: int | None = None,
    ) -> RenderResult:
        result = RenderResult()
        clip_duration = max(0.1, clip_end - clip_start)

        # Pre-flag emphasis per card so it stays stable while a card is on screen.
        card_emphasis: list[list[bool]] = [
            [self.emphasis.score(w.text, self.config.language).is_emphasis for w in card.words]
            for card in cards
        ]

        for i, card in enumerate(cards):
            if not card.words:
                continue
            layout = self.layout_engine.layout_card(card, platform_margin_v)
            next_card_start = cards[i + 1].words[0].start if i + 1 < len(cards) else None
            self._render_card(
                card, card_emphasis[i], layout, clip_start, clip_end, next_card_start, result
            )

        return result

    # -- internals -----------------------------------------------------
    def _render_card(
        self,
        card: CaptionCard,
        emphasis_flags: list[bool],
        layout,
        clip_start: float,
        clip_end: float,
        next_card_start: float | None,
        result: RenderResult,
    ) -> None:
        cfg = self.config
        words = card.words
        n = len(words)

        if cfg.layout == LAYOUT_STATIC_SENTENCE:
            self._render_static_card(card, emphasis_flags, layout, clip_start, clip_end, next_card_start, result)
            return

        for idx, word in enumerate(words):
            # Active styling must match the real spoken window exactly.
            active_start_abs = word.start
            active_end_abs = min(word.end, clip_end)
            rel_start = max(0.0, active_start_abs - clip_start)
            rel_end = max(rel_start + _MIN_EVENT_DURATION, active_end_abs - clip_start)
            if rel_end > rel_start:
                text = self._compose_text(cfg.layout, words, idx, emphasis_flags, layout.lines, active=True)
                if text:
                    result.dialogue_lines.append(
                        self._dialogue_line(rel_start, rel_end, text, layout.alignment, layout.margin_v)
                    )
                    if cfg.debug:
                        result.debug_events.append(
                            DebugEvent(
                                word=word.text, word_start=word.start, word_end=word.end,
                                event_start=rel_start, event_end=rel_end,
                                is_active=True, is_emphasis=emphasis_flags[idx], layout=cfg.layout,
                            )
                        )

            # Preserve the visible caption during a speech pause, but remove
            # active-word styling after the spoken word has actually ended.
            hold_end_abs = (words[idx + 1].start if idx + 1 < n else next_card_start)
            if hold_end_abs is None:
                hold_end_abs = min(clip_end, word.end + 0.6)
            hold_end_abs = min(clip_end, max(word.end, hold_end_abs))
            hold_start_abs = max(word.end, active_start_abs)
            if hold_end_abs - hold_start_abs >= _MIN_EVENT_DURATION:
                hold_rel_start = max(0.0, hold_start_abs - clip_start)
                hold_rel_end = min(clip_end, hold_end_abs) - clip_start
                if hold_rel_end > hold_rel_start:
                    hold_text = self._compose_text(cfg.layout, words, idx, emphasis_flags, layout.lines, active=False)
                    if hold_text and cfg.layout != LAYOUT_SINGLE_WORD:
                        result.dialogue_lines.append(
                            self._dialogue_line(hold_rel_start, hold_rel_end, hold_text, layout.alignment, layout.margin_v)
                        )

    def _render_static_card(
        self,
        card: CaptionCard,
        emphasis_flags: list[bool],
        layout,
        clip_start: float,
        clip_end: float,
        next_card_start: float | None,
        result: RenderResult,
    ) -> None:
        """STATIC_SENTENCE: one plain event for the card's whole on-screen
        span -- no active-word tracking, so unlike every other layout this
        never needs more than one Dialogue line per card.
        """
        words = card.words
        if not words:
            return
        start_abs = words[0].start
        hold_end_abs = next_card_start if next_card_start is not None else min(clip_end, words[-1].end + 0.6)
        hold_end_abs = min(clip_end, max(words[-1].end, hold_end_abs))
        rel_start = max(0.0, start_abs - clip_start)
        rel_end = hold_end_abs - clip_start
        if rel_end <= rel_start:
            return

        rendered_lines: list[str] = []
        for line_words in layout.lines:
            runs = []
            for word in line_words:
                idx = words.index(word)
                state = WordState.EMPHASIS if emphasis_flags[idx] else WordState.NORMAL
                runs.append(self._static_run_override(state) + _escape_word(word.text, self.config.uppercase))
            rendered_lines.append(" ".join(runs))
        text = r"\N".join(rendered_lines)
        if not text:
            return

        result.dialogue_lines.append(
            self._dialogue_line(rel_start, rel_end, text, layout.alignment, layout.margin_v)
        )
        if self.config.debug:
            for idx, word in enumerate(words):
                result.debug_events.append(
                    DebugEvent(
                        word=word.text, word_start=word.start, word_end=word.end,
                        event_start=rel_start, event_end=rel_end,
                        is_active=False, is_emphasis=emphasis_flags[idx], layout=self.config.layout,
                    )
                )

    def _compose_text(
        self,
        layout_style: str,
        words: list[Word],
        active_idx: int,
        emphasis_flags: list[bool],
        wrapped_lines: list[list[Word]],
        active: bool = True,
    ) -> str:
        cfg = self.config

        if layout_style == LAYOUT_SINGLE_WORD:
            return self._render_run(words[active_idx], WordState.ACTIVE if active else WordState.NORMAL)

        if layout_style == LAYOUT_CENTERED_WORD_POP:
            visible = words[: active_idx + 1]
            return self._render_progressive(visible, active_idx, emphasis_flags, active=active)

        # HIGHLIGHT_PHRASE and ROLLING_WORDS: full card visible, wrapped into lines.
        highlight_active = layout_style == LAYOUT_HIGHLIGHT_PHRASE
        rendered_lines: list[str] = []
        for line_words in wrapped_lines:
            runs = []
            for word in line_words:
                global_idx = words.index(word)  # small N per card; index() is cheap here
                is_active = global_idx == active_idx
                is_emph = emphasis_flags[global_idx]
                if is_active and active:
                    state = WordState.ACTIVE if highlight_active else WordState.NORMAL
                    anim = pop_transform_tag(cfg) if cfg.pop_animation else ""
                    override = self._override_with_anim(state, anim)
                elif is_emph:
                    override = self._static_run_override(WordState.EMPHASIS)
                else:
                    override = self._static_run_override(WordState.NORMAL)
                runs.append(override + _escape_word(word.text, cfg.uppercase))
            rendered_lines.append(" ".join(runs))
        return r"\N".join(rendered_lines)

    def _render_progressive(self, visible: list[Word], active_idx: int, emphasis_flags: list[bool], active: bool = True) -> str:
        cfg = self.config
        runs = []
        for i, word in enumerate(visible):
            if i == active_idx and active:
                anim = pop_transform_tag(cfg) if cfg.pop_animation else ""
                override = self._override_with_anim(WordState.ACTIVE, anim)
            elif emphasis_flags[i]:
                override = self._static_run_override(WordState.EMPHASIS)
            else:
                override = self._static_run_override(WordState.NORMAL)
            runs.append(override + _escape_word(word.text, cfg.uppercase))
        # Simple centered wrap for progressive reveal: keep on one line up to
        # max_chars_per_line * max_lines worth of text, otherwise break by
        # max_words_per_line so long build-ups still respect the safe area.
        max_per_line = max(1, cfg.max_words_per_line)
        lines = [runs[i:i + max_per_line] for i in range(0, len(runs), max_per_line)]
        lines = lines[-max(1, cfg.max_lines):]
        return r"\N".join(" ".join(line) for line in lines)

    def _render_run(self, word: Word, state: WordState) -> str:
        cfg = self.config
        anim = pop_transform_tag(cfg) if cfg.pop_animation else static_scale_tag(cfg.active_word_scale)
        override = self._override_with_anim(state, anim)
        return override + _escape_word(word.text, cfg.uppercase)

    def _override_with_anim(self, state: WordState, anim: str) -> str:
        base = self.style_engine.word_override(state)  # "{...}"
        inner = base[1:-1]
        return "{" + inner + anim + "}"

    def _static_run_override(self, state: WordState) -> str:
        cfg = self.config
        base = self.style_engine.word_override(state)
        inner = base[1:-1]
        scale = cfg.emphasis_scale if state is WordState.EMPHASIS else 1.0
        return "{" + inner + static_scale_tag(scale) + "}"

    def _dialogue_line(self, rel_start: float, rel_end: float, text: str, alignment: int, margin_v: int) -> str:
        override_pos = f"{{\\an{alignment}}}"
        return (
            f"Dialogue: 0,{_fmt_ass_time(rel_start)},{_fmt_ass_time(rel_end)},Default,,0,0,{margin_v},,"
            f"{override_pos}{text}"
        )
