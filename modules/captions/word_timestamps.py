"""WordTimestampProcessor — turns raw transcript entries into a clean,
monotonically-ordered sequence of `Word` objects clipped to a render window.

Design goals (spec sections 8 and 18):
    * Prefer true word-level timestamps (e.g. faster-whisper `words`) whenever
      they are present and cover a reasonable fraction of the cue's tokens.
    * Fall back to an estimated even split across the cue span when word
      timestamps are missing or unreliable, and mark those words as
      estimated so callers/tests can tell accurate timing from a guess.
    * Never crash on malformed input: missing fields, overlapping or
      identical timestamps, empty text, or an empty transcript all degrade
      gracefully to an empty or repaired result instead of raising.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_SEPARATOR_CHARS = ("|", "\u00a6", "\uff5c", "\u2223", "\u2503", "\u2502")


def clean_text(text: Any) -> str:
    """Strip stray separator characters transcript providers sometimes leak
    and normalize whitespace. Mirrors the legacy `_clean_caption_text`.
    """
    value = str(text)
    for token in _SEPARATOR_CHARS:
        value = value.replace(token, " ")
    value = value.replace("\\", " ")
    return re.sub(r"\s+", " ", value).strip()


@dataclass(frozen=True)
class Word:
    """A single spoken word with a resolved, clip-relative-safe time window."""

    text: str
    start: float          # absolute seconds, source timeline
    end: float             # absolute seconds, source timeline
    estimated: bool = False  # True if timing came from fallback estimation.
    timing_source: str = "word-level"  # "word-level" or "cue-estimate"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class WordTimestampProcessor:
    """Normalizes a transcript (list of cue dicts) into `Word` objects.

    Each cue dict is expected to look like:
        {"start": float, "duration": float, "text": str, "words": [ {word,start,end}, ... ] }
    `words` is optional; when absent or unreliable, timing is estimated by
    splitting the cue's duration evenly across its whitespace-separated tokens.
    """

    def __init__(self, min_word_duration: float = 0.02):
        self.min_word_duration = max(0.005, float(min_word_duration))

    def process(
        self,
        transcript: list[dict[str, Any]] | None,
        clip_start: float,
        clip_end: float,
    ) -> list[Word]:
        clip_start = float(clip_start)
        clip_end = float(clip_end)
        if clip_end <= clip_start:
            return []

        cues = self._normalize_cues(transcript)
        if not cues:
            return []

        words: list[Word] = []
        for i, (cue_start, cue_end, text, raw_words) in enumerate(cues):
            if cue_end <= clip_start or cue_start >= clip_end:
                continue
            next_start = cues[i + 1][0] if i + 1 < len(cues) else cue_end
            effective_start = max(clip_start, cue_start)
            effective_end = min(clip_end, max(cue_start + 0.05, next_start))
            if effective_end <= effective_start:
                continue

            tokens = text.split()
            if not tokens:
                continue

            timed = self._resolve_word_timing(raw_words, tokens, effective_start, effective_end, clip_start, clip_end)
            words.extend(timed)

        return self._repair_monotonicity(words)

    # -- internal ----------------------------------------------------------
    def _normalize_cues(
        self, transcript: list[dict[str, Any]] | None
    ) -> list[tuple[float, float, str, list[Any] | None]]:
        cues: list[tuple[float, float, str, list[Any] | None]] = []
        for entry in transcript or []:
            if not isinstance(entry, dict):
                continue
            try:
                start = float(entry.get("start", 0.0))
                duration = max(0.05, float(entry.get("duration", 0.0)))
            except (TypeError, ValueError):
                continue
            text = clean_text(entry.get("text", ""))
            if not text:
                continue
            raw_words = entry.get("words")
            raw_words = raw_words if isinstance(raw_words, list) else None
            cues.append((start, start + duration, text, raw_words))
        cues.sort(key=lambda c: c[0])
        return cues

    def _resolve_word_timing(
        self,
        raw_words: list[Any] | None,
        tokens: list[str],
        effective_start: float,
        effective_end: float,
        clip_start: float,
        clip_end: float,
    ) -> list[Word]:
        timed_real: list[Word] = []
        if raw_words:
            for raw in raw_words:
                if not isinstance(raw, dict):
                    continue
                word_text = clean_text(raw.get("word", ""))
                try:
                    w0 = float(raw.get("start", effective_start))
                    w1 = float(raw.get("end", w0 + self.min_word_duration))
                except (TypeError, ValueError):
                    continue
                if w1 <= w0:
                    w1 = w0 + self.min_word_duration
                if not word_text or w1 <= clip_start or w0 >= clip_end:
                    continue
                timed_real.append(Word(word_text, max(clip_start, w0), min(clip_end, w1), estimated=False, timing_source="word-level"))

        # Real word timestamps are trusted only if they cover at least half
        # the cue's tokens — a partial/garbled word list is worse than a
        # clean even-split estimate.
        if timed_real and len(timed_real) >= max(1, len(tokens) // 2):
            return timed_real

        span = max(0.05, effective_end - effective_start)
        step = span / len(tokens)
        estimated: list[Word] = []
        for i, token in enumerate(tokens):
            w0 = effective_start + step * i
            w1 = effective_start + step * (i + 1)
            estimated.append(Word(token, w0, w1, estimated=True, timing_source="cue-estimate"))
        return estimated

    def _repair_monotonicity(self, words: list[Word]) -> list[Word]:
        """Guarantee non-decreasing, non-overlapping start times.

        Real ASR word timestamps can occasionally overlap or repeat
        (e.g. two words sharing an identical timestamp). We nudge later
        words forward by the minimum duration rather than dropping them,
        so no spoken word silently disappears from the captions.
        """
        if not words:
            return []
        words = sorted(words, key=lambda w: (w.start, w.end))
        repaired: list[Word] = [words[0]]
        for word in words[1:]:
            prev = repaired[-1]
            start = max(word.start, prev.start + self.min_word_duration)
            end = max(word.end, start + self.min_word_duration)
            repaired.append(Word(word.text, start, end, word.estimated, word.timing_source))
        return repaired
