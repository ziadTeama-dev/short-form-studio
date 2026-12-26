"""Premium word-by-word caption engine.

Public surface:
    CaptionConfig, build_config, resolve_style_name, PRESETS, THEMES
    CaptionEngine, CaptionBuildResult, build_caption_ass
"""
from __future__ import annotations

from .config import (
    ALL_LAYOUTS,
    CaptionConfig,
    DEFAULT_PRESET,
    LAYOUT_CENTERED_WORD_POP,
    LAYOUT_HIGHLIGHT_PHRASE,
    LAYOUT_ROLLING_WORDS,
    LAYOUT_SINGLE_WORD,
    LAYOUT_STATIC_SENTENCE,
    LEGACY_STYLE_MAP,
    PRESETS,
    THEMES,
    build_config,
    resolve_style_name,
)
from .emphasis import EmphasisDetector, EmphasisResult
from .engine import CaptionBuildResult, CaptionEngine, build_caption_ass
from .segmenter import CaptionCard, CaptionSegmenter
from .word_timestamps import Word, WordTimestampProcessor

__all__ = [
    "ALL_LAYOUTS", "CaptionConfig", "DEFAULT_PRESET",
    "LAYOUT_CENTERED_WORD_POP", "LAYOUT_HIGHLIGHT_PHRASE", "LAYOUT_ROLLING_WORDS", "LAYOUT_SINGLE_WORD",
    "LAYOUT_STATIC_SENTENCE",
    "LEGACY_STYLE_MAP", "PRESETS", "THEMES", "build_config", "resolve_style_name",
    "EmphasisDetector", "EmphasisResult", "resolve_caption_selection",
    "CaptionBuildResult", "CaptionEngine", "build_caption_ass",
    "CaptionCard", "CaptionSegmenter",
    "Word", "WordTimestampProcessor",
]

from .selection import resolve_caption_selection
