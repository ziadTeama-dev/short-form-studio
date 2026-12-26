"""CaptionLayoutEngine — turns a CaptionCard into concrete on-screen lines.

Two responsibilities:
    1. Balanced line-wrapping (section 10/11): fill lines close to evenly so a
       stray single word never gets stranded alone on the last line when a
       small shuffle avoids it, and punctuation always stays glued to its word.
    2. Safe-zone placement (section 5): resolve the platform's UI-safe margin
       plus the config's own margins into an ASS alignment + MarginV pair.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import CaptionConfig, POSITION_BOTTOM, POSITION_MIDDLE, POSITION_TOP
from .segmenter import CaptionCard
from .word_timestamps import Word


@dataclass
class CardLayout:
    lines: list[list[Word]]           # words grouped into display lines, in order
    alignment: int                     # ASS \an alignment code (2=bottom-center, 5=middle-center, 8=top-center)
    margin_v: int                      # ASS MarginV in the 1080x1920 script coordinate space


def wrap_words(
    words: list[Word],
    max_words_per_line: int,
    max_chars_per_line: int,
    max_lines: int,
) -> list[list[Word]]:
    """Greedy-fill wrap with a rebalance pass.

    Greedy fill can strand a single short word alone on the final line
    (e.g. "I started building / momentum" -> "momentum" alone). When that
    happens and the previous line has room, we pull one word down to even
    things out, which reads far more naturally.
    """
    if not words:
        return []

    max_words_per_line = max(1, int(max_words_per_line))
    max_chars_per_line = max(4, int(max_chars_per_line))
    max_lines = max(1, int(max_lines))

    lines: list[list[Word]] = []
    current: list[Word] = []

    def line_len(ws: list[Word]) -> int:
        return len(" ".join(w.text for w in ws))

    for word in words:
        trial = current + [word]
        if current and (len(current) >= max_words_per_line or line_len(trial) > max_chars_per_line):
            lines.append(current)
            current = [word]
        else:
            current = trial
    if current:
        lines.append(current)

    # Enforce max_lines by merging overflow lines' words back onto the tail
    # (should be rare given the segmenter's own char budget, but stay safe).
    if len(lines) > max_lines:
        keep, overflow = lines[:max_lines - 1], lines[max_lines - 1:]
        merged_tail = [w for line in overflow for w in line]
        keep.append(merged_tail)
        lines = keep

    # Rebalance: if the last line has just one word and the line before it
    # has room to take one fewer word without breaking the char budget,
    # shift a word down so neither line looks stranded.
    if len(lines) >= 2 and len(lines[-1]) == 1 and len(lines[-2]) > 1:
        candidate_prev = lines[-2][:-1]
        candidate_last = [lines[-2][-1]] + lines[-1]
        if (
            line_len(candidate_last) <= max_chars_per_line
            and len(candidate_last) <= max_words_per_line
            and candidate_prev
        ):
            lines[-2] = candidate_prev
            lines[-1] = candidate_last

    return lines


class CaptionLayoutEngine:
    def __init__(self, config: CaptionConfig, canvas_width: int = 1080, canvas_height: int = 1920):
        self.config = config
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

    def layout_card(self, card: CaptionCard, platform_margin_v: int | None = None) -> CardLayout:
        cfg = self.config
        lines = wrap_words(card.words, cfg.max_words_per_line, cfg.max_chars_per_line, cfg.max_lines)

        alignment, margin_v = self._resolve_position(platform_margin_v)
        return CardLayout(lines=lines, alignment=alignment, margin_v=margin_v)

    def _resolve_position(self, platform_margin_v: int | None) -> tuple[int, int]:
        cfg = self.config
        if cfg.position == POSITION_TOP:
            # ASS top alignment (7/8/9) measures MarginV from the TOP of frame.
            return 8, max(cfg.safe_margin_top, 0)
        if cfg.position == POSITION_MIDDLE:
            # Middle alignment ignores MarginV in libass but we keep a sane
            # value for any consumer that inspects it directly.
            return 5, 0
        # Bottom-center (default): respect whichever safe margin is larger —
        # the platform's own UI safe-zone, or the config's requested margin —
        # so captions are never hidden behind platform chrome (section 5).
        bottom = cfg.safe_margin_bottom
        if platform_margin_v is not None:
            bottom = max(bottom, platform_margin_v)
        return 2, max(0, bottom)
