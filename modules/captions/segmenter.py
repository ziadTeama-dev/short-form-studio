"""CaptionSegmenter — groups timed words into on-screen "cards".

A card is the set of words that are visually present together at one moment
(what layout/highlight styles then render). Blind "every N words" chunking
produces awkward breaks, so this groups words using several signals, in
priority order:

    1. Hard sentence-ending punctuation (. ! ? ...) always closes a card.
    2. A speech pause >= `pause_break_seconds` between two words closes a card
       (silence is a natural phrase boundary).
    3. A soft boundary (, ; :) is *preferred* when a card is nearly full,
       so a break lands after "I started building," rather than mid-clause.
    4. Hard caps: `max_words_per_card` and a character budget derived from
       `max_chars_per_line` * `max_lines` always apply as a final backstop.

`max_words_per_card` is layout-driven: the single-word layout uses 1, the
rolling/highlight layouts use `max_words_per_line * max_lines`, and the
centered-word-pop layout is allowed a larger natural-language chunk since it
reveals words progressively rather than needing the whole card to fit at once.
"""
from __future__ import annotations

from dataclasses import dataclass

from .word_timestamps import Word

_SENTENCE_END = (".", "!", "?", "\u2026")
_SOFT_BREAK = (",", ";", ":")


@dataclass
class CaptionCard:
    words: list[Word]

    @property
    def start(self) -> float:
        return self.words[0].start if self.words else 0.0

    @property
    def end(self) -> float:
        return self.words[-1].end if self.words else 0.0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def _ends_sentence(word: Word) -> bool:
    return word.text.rstrip("\u2019'\")]").endswith(_SENTENCE_END)


def _ends_soft(word: Word) -> bool:
    return word.text.rstrip("\u2019'\")]").endswith(_SOFT_BREAK)


class CaptionSegmenter:
    def __init__(
        self,
        max_words_per_card: int = 8,
        max_chars_per_card: int = 52,
        pause_break_seconds: float = 0.45,
        reading_speed_wpm: float = 220.0,
    ):
        self.max_words_per_card = max(1, int(max_words_per_card))
        self.max_chars_per_card = max(4, int(max_chars_per_card))
        self.pause_break_seconds = max(0.05, float(pause_break_seconds))
        self.reading_speed_wpm = max(60.0, float(reading_speed_wpm))

    def segment(self, words: list[Word]) -> list[CaptionCard]:
        if not words:
            return []
        if self.max_words_per_card == 1:
            return [CaptionCard([w]) for w in words]

        cards: list[CaptionCard] = []
        current: list[Word] = []
        current_chars = 0

        for i, word in enumerate(words):
            projected_chars = current_chars + len(word.text) + (1 if current else 0)
            would_overflow = (
                len(current) + 1 > self.max_words_per_card
                or projected_chars > self.max_chars_per_card
            )

            if current and would_overflow:
                cards.append(CaptionCard(current))
                current = []
                current_chars = 0
            elif current:
                gap = word.start - current[-1].end
                if gap >= self.pause_break_seconds:
                    cards.append(CaptionCard(current))
                    current = []
                    current_chars = 0
                elif _ends_sentence(current[-1]) and len(current) >= 2:
                    cards.append(CaptionCard(current))
                    current = []
                    current_chars = 0
                elif (
                    _ends_soft(current[-1])
                    and len(current) >= max(2, self.max_words_per_card - 2)
                ):
                    # Prefer to break at a comma/semicolon once the card is
                    # nearly full, rather than forcing an arbitrary mid-clause
                    # cut a word or two later.
                    cards.append(CaptionCard(current))
                    current = []
                    current_chars = 0

            current.append(word)
            current_chars = len(" ".join(w.text for w in current))

            if _ends_sentence(word) and i + 1 < len(words):
                # Look ahead: only force-close on a sentence end if there IS
                # a next word (otherwise the trailing append below handles it).
                cards.append(CaptionCard(current))
                current = []
                current_chars = 0

        if current:
            cards.append(CaptionCard(current))

        return cards
