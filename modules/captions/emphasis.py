"""EmphasisDetector — flags words worth extra visual weight.

This is a lightweight, dependency-free heuristic scorer, not an ML model:
it looks for numbers/currency/percentages, a curated list of high-energy or
emotionally loaded words, superlatives, and (optionally) profanity. It is
intentionally conservative — under-flagging is far less distracting than a
caption where every other word is highlighted.

Detection is english-centric by design (the curated word lists are English).
For non-English languages, only the language-agnostic signals (numbers,
currency symbols, punctuation-driven excitement, ALL-CAPS tokens) are used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER_RE = re.compile(r"^[\$\u00a3\u20ac]?\d[\d,]*(\.\d+)?%?[kKmMbB]?\+?$")
_CURRENCY_PREFIX_RE = re.compile(r"^[\$\u00a3\u20ac]")

_POWER_WORDS = {
    "never", "always", "best", "worst", "biggest", "huge", "massive", "insane",
    "crazy", "unbelievable", "incredible", "shocking", "secret", "proven",
    "guaranteed", "free", "instantly", "everyone", "nobody", "everything",
    "nothing", "warning", "urgent", "breaking", "exclusive", "banned",
    "illegal", "dangerous", "deadly", "life-changing", "mind-blowing",
    "stop", "wait", "listen", "look", "watch", "amazing", "insane", "wild",
    "brutal", "savage", "epic", "legendary", "ultimate", "extreme",
}

_EMOTION_WORDS = {
    "love", "hate", "fear", "terrified", "scared", "excited", "thrilled",
    "furious", "angry", "devastated", "heartbroken", "grateful", "proud",
    "embarrassed", "shocked", "surprised", "obsessed", "desperate", "regret",
}

_PROFANITY_WORDS = {
    "damn", "hell", "shit", "fuck", "fucking", "ass", "bitch", "crap",
}

_STRONG_VERBS = {
    "destroyed", "crushed", "dominated", "exploded", "transformed",
    "revealed", "exposed", "discovered", "unlocked", "achieved", "built",
    "launched", "quit", "fired", "won", "lost", "beat", "broke", "changed",
}


@dataclass(frozen=True)
class EmphasisResult:
    is_emphasis: bool
    reason: str = ""  # "number" | "power_word" | "emotion" | "verb" | "profanity" | "allcaps" | ""


class EmphasisDetector:
    def __init__(self, enabled: bool = True, include_profanity: bool = False):
        self.enabled = enabled
        self.include_profanity = include_profanity

    def score(self, word: str, language: str = "en") -> EmphasisResult:
        if not self.enabled or not word:
            return EmphasisResult(False)

        stripped = word.strip(".,!?;:\u2019'\"()[]")
        if not stripped:
            return EmphasisResult(False)

        # Numbers, currency, percentages — language-agnostic.
        if _NUMBER_RE.match(stripped):
            return EmphasisResult(True, "number")
        if _CURRENCY_PREFIX_RE.match(stripped):
            return EmphasisResult(True, "number")

        # A token typed in ALL CAPS (2+ letters) in the source transcript
        # is a strong, language-agnostic signal of vocal emphasis.
        letters = [c for c in stripped if c.isalpha()]
        if len(letters) >= 2 and stripped == stripped.upper() and stripped.lower() != stripped:
            return EmphasisResult(True, "allcaps")

        if language.lower().split("-")[0] != "en":
            return EmphasisResult(False)

        lowered = stripped.lower()
        if lowered in _POWER_WORDS:
            return EmphasisResult(True, "power_word")
        if lowered in _EMOTION_WORDS:
            return EmphasisResult(True, "emotion")
        if lowered in _STRONG_VERBS:
            return EmphasisResult(True, "verb")
        if self.include_profanity and lowered in _PROFANITY_WORDS:
            return EmphasisResult(True, "profanity")

        return EmphasisResult(False)

    def annotate(self, words: list[str], language: str = "en") -> list[bool]:
        """Convenience helper: score a list of word strings, return a
        parallel list of booleans."""
        return [self.score(w, language).is_emphasis for w in words]
