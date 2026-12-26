"""Centralized configuration for the viral word-by-word caption engine.

Every visual/behavioral knob for the caption system lives in `CaptionConfig`.
Nothing downstream should hard-code a color, font, size, or timing constant;
new looks are added here as a THEME or PRESET, not by branching renderer code.

Layers (later layers override earlier ones):
    DEFAULTS  ->  PRESET  ->  THEME  ->  explicit caller overrides

This mirrors how a real editing tool works: pick a preset ("Viral"), pick a
color theme ("VIRAL_YELLOW"), then tweak individual fields if you want to.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

# Languages that are read right-to-left. The renderer relies on libass +
# fribidi/harfbuzz for correct glyph shaping/reordering; this set is only
# used to choose sensible defaults (font, alignment sanity checks) and to
# let the caption engine make language-aware decisions elsewhere.
RTL_LANGUAGES: frozenset[str] = frozenset({"ar", "he", "fa", "ur"})

# Sensible default typeface per RTL language, used only when the caller
# hasn't explicitly requested a font. Latin display fonts (Poppins, Anton,
# etc.) generally lack Arabic/Hebrew glyph coverage or proper shaping;
# fontconfig will substitute the closest installed match for any of these
# if the exact family isn't present, the same graceful fallback the rest of
# the engine relies on.
RTL_DEFAULT_FONTS: dict[str, str] = {
    "ar": "Amiri", "fa": "Amiri", "ur": "Noto Nastaliq Urdu", "he": "Noto Sans Hebrew",
}

def infer_caption_language(text: str, fallback: str = "en") -> str:
    """Infer common RTL scripts for the UI's ``auto`` caption-language mode.

    This is deliberately a script detector, not a general natural-language
    classifier. It catches Arabic/Persian/Urdu-script captions and Hebrew so
    the caption engine selects an RTL-capable font before falling back to the
    requested default for Latin and other scripts.
    """
    arabic_letters = 0
    hebrew_letters = 0
    for char in str(text or ""):
        codepoint = ord(char)
        if char.isalpha() and (
            0x0600 <= codepoint <= 0x06FF
            or 0x0750 <= codepoint <= 0x077F
            or 0x08A0 <= codepoint <= 0x08FF
            or 0xFB50 <= codepoint <= 0xFDFF
            or 0xFE70 <= codepoint <= 0xFEFF
        ):
            arabic_letters += 1
        elif char.isalpha() and 0x0590 <= codepoint <= 0x05FF:
            hebrew_letters += 1
    if arabic_letters >= 2 and arabic_letters >= hebrew_letters:
        return "ar"
    if hebrew_letters >= 2:
        return "he"
    return str(fallback or "en")

LayoutStyle = str  # one of the LAYOUT_* constants below, kept as str for easy JSON/config use
LAYOUT_CENTERED_WORD_POP = "centered_word_pop"   # Style A: progressive reveal, big & centered
LAYOUT_ROLLING_WORDS = "rolling_words"           # Style B: small rolling window of words
LAYOUT_SINGLE_WORD = "single_word"               # Style C: one dominant word at a time
LAYOUT_HIGHLIGHT_PHRASE = "highlight_phrase"     # Style D: full phrase, active word highlighted
LAYOUT_STATIC_SENTENCE = "static_sentence"       # Style E: full phrase, no per-word highlight/animation at all

ALL_LAYOUTS: tuple[str, ...] = (
    LAYOUT_CENTERED_WORD_POP,
    LAYOUT_ROLLING_WORDS,
    LAYOUT_SINGLE_WORD,
    LAYOUT_HIGHLIGHT_PHRASE,
    LAYOUT_STATIC_SENTENCE,
)

Position = str
POSITION_BOTTOM = "bottom_center"
POSITION_MIDDLE = "middle_center"
POSITION_TOP = "top_center"


@dataclass(frozen=True)
class CaptionConfig:
    """All visual + behavioral parameters for a caption render.

    Field names intentionally mirror the `captionConfig` shape from the
    product spec (camelCase concepts, snake_case Python attributes) so the
    mapping between the two is obvious.
    """

    # --- identity -----------------------------------------------------
    preset: str = "viral"
    theme: str = "VIRAL_YELLOW"
    layout: LayoutStyle = LAYOUT_HIGHLIGHT_PHRASE

    # --- typography -----------------------------------------------------
    font_family: str = "Poppins"
    font_size: int = 78
    font_weight: int = 800          # 400 regular .. 900 black. Mapped to ASS Bold flag + font lookup.
    letter_spacing: float = 0.0     # extra px between glyphs (ASS \fsp)
    line_spacing: float = 1.05      # multiplier, applied as extra margin between wrapped lines
    uppercase: bool = True

    # --- segmentation ---------------------------------------------------
    max_words_per_line: int = 4
    max_lines: int = 2
    max_chars_per_line: int = 26
    reading_speed_wpm: float = 220.0     # used by the segmenter to size cards to a comfortable read
    pause_break_seconds: float = 0.45    # a speech gap >= this forces a new caption card

    # --- base colors (hex, "#RRGGBB" or "#RRGGBBAA") --------------------
    text_color: str = "#FFFFFF"
    active_word_color: str = "#FFD400"
    emphasis_word_color: str = "#FFD400"
    stroke_color: str = "#000000"

    # --- stroke / shadow / glow -----------------------------------------
    stroke_width: float = 6.0
    shadow: bool = True
    shadow_strength: float = 2.0
    glow: bool = False
    glow_strength: float = 6.0
    opacity: float = 1.0

    # --- active-word animation -------------------------------------------
    active_word_scale: float = 1.12
    emphasis_scale: float = 1.06
    pop_animation: bool = True
    pop_duration_ms: int = 220
    pop_start_scale: float = 0.85   # starting scale of the pop-in, section 3 ("0.85 -> 1.10 -> 1.00")
    pop_overshoot: float = 1.10     # peak scale, expressed as a multiplier ON TOP of active_word_scale

    # --- layout / position ------------------------------------------------
    position: Position = POSITION_BOTTOM
    safe_margin_bottom: int = 180   # px, in the profile's 1080-wide coordinate space (scaled to output canvas)
    safe_margin_top: int = 120
    safe_margin_sides: int = 60

    # --- emphasis detection -------------------------------------------------
    emphasis_enabled: bool = True
    emphasis_include_profanity: bool = False

    # --- language / i18n --------------------------------------------------
    language: str = "en"

    # --- misc ---------------------------------------------------------------
    debug: bool = False

    # ---- derived helpers -----------------------------------------------
    @property
    def is_rtl(self) -> bool:
        return self.language.lower().split("-")[0] in RTL_LANGUAGES

    def with_overrides(self, **kwargs: Any) -> "CaptionConfig":
        """Return a copy with the given fields overridden, dropping unknown/None keys."""
        clean = {k: v for k, v in kwargs.items() if v is not None and hasattr(self, k)}
        return replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


# ---------------------------------------------------------------------------
# THEMES — color/typography palettes only. Section 7.
# ---------------------------------------------------------------------------
THEMES: dict[str, dict[str, Any]] = {
    "VIRAL_YELLOW": {
        "text_color": "#FFFFFF", "active_word_color": "#FFD400", "emphasis_word_color": "#FFD400",
        "stroke_color": "#000000", "stroke_width": 6.0, "shadow": True, "glow": False,
    },
    "VIRAL_RED": {
        "text_color": "#FFFFFF", "active_word_color": "#FF3B30", "emphasis_word_color": "#FF3B30",
        "stroke_color": "#000000", "stroke_width": 6.0, "shadow": True, "glow": False,
    },
    "VIRAL_BLUE": {
        "text_color": "#FFFFFF", "active_word_color": "#3DB2FF", "emphasis_word_color": "#3DB2FF",
        "stroke_color": "#000000", "stroke_width": 6.0, "shadow": True, "glow": False,
    },
    "CLEAN_WHITE": {
        "text_color": "#FFFFFF", "active_word_color": "#FFFFFF", "emphasis_word_color": "#EAEAEA",
        "stroke_color": "#000000", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
    "NEON": {
        "text_color": "#F5F5F5", "active_word_color": "#39FF14", "emphasis_word_color": "#00E5FF",
        "stroke_color": "#0A0014", "stroke_width": 3.0, "shadow": False, "glow": True, "glow_strength": 9.0,
    },
    "MINIMAL": {
        "text_color": "#EAF0F5", "active_word_color": "#EAF0F5", "emphasis_word_color": "#C9D4DC",
        "stroke_color": "#1A1A1A", "stroke_width": 1.0, "shadow": True, "shadow_strength": 1.0, "glow": False,
    },
    # Inspired by the general visual principles of popular high-retention
    # creator captions (large, punchy, high-contrast). Original implementation;
    # no proprietary assets, code, or exact styling are copied.
    "HORMOZI_INSPIRED": {
        "text_color": "#FFFFFF", "active_word_color": "#2BD24C", "emphasis_word_color": "#FFD400",
        "stroke_color": "#000000", "stroke_width": 8.0, "shadow": True, "shadow_strength": 3.0, "glow": False,
        "font_weight": 900,
    },
    # Solid-color themes: unlike the VIRAL_*/NEON/etc. themes above (which
    # only color the ACTIVE word against a white resting color, since
    # they're built for the highlight-style layouts), these set text_color
    # itself -- the color every word actually uses -- which is what a
    # layout with no active-word state (STATIC_SENTENCE) needs to be
    # visibly colorable at all. Also fine to use with the animated layouts;
    # active_word_color is set to match so there's no jarring mismatch.
    "SOLID_WHITE": {
        "text_color": "#FFFFFF", "active_word_color": "#FFFFFF", "emphasis_word_color": "#FFD400",
        "stroke_color": "#000000", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
    "SOLID_YELLOW": {
        "text_color": "#FFD400", "active_word_color": "#FFD400", "emphasis_word_color": "#FFFFFF",
        "stroke_color": "#000000", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
    "SOLID_RED": {
        "text_color": "#FF3B30", "active_word_color": "#FF3B30", "emphasis_word_color": "#FFFFFF",
        "stroke_color": "#000000", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
    "SOLID_BLUE": {
        "text_color": "#3DB2FF", "active_word_color": "#3DB2FF", "emphasis_word_color": "#FFFFFF",
        "stroke_color": "#000000", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
    "SOLID_GREEN": {
        "text_color": "#2BD24C", "active_word_color": "#2BD24C", "emphasis_word_color": "#FFFFFF",
        "stroke_color": "#000000", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
    "SOLID_BLACK": {
        "text_color": "#111111", "active_word_color": "#111111", "emphasis_word_color": "#FF3B30",
        "stroke_color": "#FFFFFF", "stroke_width": 2.5, "shadow": True, "glow": False,
    },
}

# ---------------------------------------------------------------------------
# PRESETS — full editorial packages (typography + timing + layout). Section 15.
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict[str, Any]] = {
    "viral": {
        "theme": "VIRAL_YELLOW", "layout": LAYOUT_HIGHLIGHT_PHRASE,
        "font_size": 82, "font_weight": 800, "max_words_per_line": 4, "max_lines": 2,
        "active_word_scale": 1.16, "pop_animation": True, "pop_duration_ms": 200,
        "stroke_width": 7.0, "shadow": True, "uppercase": True,
    },
    "clean": {
        "theme": "CLEAN_WHITE", "layout": LAYOUT_ROLLING_WORDS,
        "font_size": 64, "font_weight": 600, "max_words_per_line": 5, "max_lines": 2,
        "active_word_scale": 1.04, "pop_animation": False,
        "stroke_width": 2.0, "shadow": True, "uppercase": False,
    },
    "podcast": {
        "theme": "CLEAN_WHITE", "layout": LAYOUT_HIGHLIGHT_PHRASE,
        "font_size": 70, "font_weight": 700, "max_words_per_line": 5, "max_lines": 2,
        "active_word_scale": 1.08, "pop_animation": True, "pop_duration_ms": 160,
        "stroke_width": 3.5, "shadow": True, "uppercase": False,
        "active_word_color": "#FFD400", "emphasis_word_color": "#FFD400",
    },
    "cinematic": {
        "theme": "MINIMAL", "layout": LAYOUT_SINGLE_WORD,
        "font_size": 54, "font_weight": 500, "max_words_per_line": 6, "max_lines": 1,
        "active_word_scale": 1.03, "pop_animation": True, "pop_duration_ms": 260,
        "stroke_width": 1.5, "shadow": True, "uppercase": False, "letter_spacing": 1.5,
        "position": POSITION_MIDDLE,
    },
    "high_energy": {
        "theme": "VIRAL_RED", "layout": LAYOUT_CENTERED_WORD_POP,
        "font_size": 90, "font_weight": 900, "max_words_per_line": 3, "max_lines": 2,
        "active_word_scale": 1.28, "pop_animation": True, "pop_duration_ms": 150, "pop_overshoot": 1.18,
        "stroke_width": 8.0, "shadow": True, "uppercase": True,
        "emphasis_scale": 1.14,
    },
    # A genuinely plain style: the full sentence/phrase sits on screen the
    # whole time it's being spoken with NO per-word color change and NO pop
    # animation -- every word renders identically (classic subtitle look).
    # Pick any theme (--caption-theme / the Color theme dropdown) to change
    # its color; unlike the other presets, that color applies uniformly
    # since there's no separate "active word" state to differ from it.
    "subtitle": {
        "theme": "SOLID_WHITE", "layout": LAYOUT_STATIC_SENTENCE,
        "font_size": 64, "font_weight": 600, "max_words_per_line": 6, "max_lines": 2,
        "pop_animation": False, "uppercase": False, "stroke_width": 2.5, "shadow": True,
        "emphasis_enabled": False,
    },
}

DEFAULT_PRESET = "viral"


def build_config(
    preset: str | None = None,
    theme: str | None = None,
    layout: str | None = None,
    **overrides: Any,
) -> CaptionConfig:
    """Resolve a `CaptionConfig` from a preset name, optional theme override,
    optional layout override, and any explicit field overrides.

    Unknown preset/theme names fall back to sensible defaults instead of
    raising, since this is frequently driven by user-facing UI dropdowns.

    Precedence (lowest to highest): the preset's own theme palette -> the
    preset's own typography/timing/accent overrides -> an explicitly
    requested `theme` (if the caller asked for a *different* palette than
    the preset's default, that palette fully applies) -> explicit field
    overrides. This lets a preset like "podcast" pick its own accent color
    on top of a base theme, while a caller who explicitly asks for a theme
    still gets that theme's full palette.
    """
    preset_name = preset if preset in PRESETS else DEFAULT_PRESET
    preset_dict = dict(PRESETS[preset_name])
    preset_theme_name = preset_dict.get("theme", "VIRAL_YELLOW")
    base_theme_name = preset_theme_name if preset_theme_name in THEMES else "VIRAL_YELLOW"

    merged: dict[str, Any] = {}
    merged.update(THEMES[base_theme_name])
    merged.update(preset_dict)
    merged["preset"] = preset_name

    if theme is not None:
        theme_name = theme if theme in THEMES else base_theme_name
        merged.update(THEMES[theme_name])
        merged["theme"] = theme_name
    else:
        merged["theme"] = base_theme_name

    if layout in ALL_LAYOUTS:
        merged["layout"] = layout

    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    # Language-aware font default: only kicks in when the caller didn't
    # explicitly ask for a font family, so an RTL script isn't rendered in a
    # Latin display face that lacks proper glyph coverage/shaping.
    lang = str(merged.get("language", "en")).lower().split("-")[0]
    if lang in RTL_DEFAULT_FONTS and "font_family" not in overrides:
        merged["font_family"] = RTL_DEFAULT_FONTS[lang]

    valid_fields = CaptionConfig.__dataclass_fields__
    filtered = {k: v for k, v in merged.items() if k in valid_fields}
    return CaptionConfig(**filtered)


# Legacy style-name compatibility: the original engine exposed four caption
# styles ("bold", "highlight", "minimal", "elegant") directly to the UI and
# to `process_clip`. These are mapped onto the new preset/theme/layout system
# so old callers keep working without any code changes.
LEGACY_STYLE_MAP: dict[str, dict[str, Any]] = {
    "bold": {"preset": "viral", "theme": "VIRAL_YELLOW", "layout": LAYOUT_HIGHLIGHT_PHRASE},
    "highlight": {"preset": "high_energy", "theme": "VIRAL_YELLOW", "layout": LAYOUT_HIGHLIGHT_PHRASE},
    "minimal": {"preset": "clean", "theme": "CLEAN_WHITE", "layout": LAYOUT_ROLLING_WORDS},
    "elegant": {"preset": "cinematic", "theme": "MINIMAL", "layout": LAYOUT_SINGLE_WORD},
    "plain": {"preset": "subtitle", "theme": "SOLID_WHITE", "layout": LAYOUT_STATIC_SENTENCE},
    "normal": {"preset": "subtitle", "theme": "SOLID_WHITE", "layout": LAYOUT_STATIC_SENTENCE},
}


def resolve_style_name(style: str) -> dict[str, Any]:
    """Map any style token — legacy ("bold"/"highlight"/"minimal"/"elegant"),
    a preset name ("viral"/"clean"/...), or a theme name ("viral_yellow"/...) —
    to preset/theme/layout kwargs for `build_config`.
    """
    key = str(style or "").strip()
    if key in LEGACY_STYLE_MAP:
        return dict(LEGACY_STYLE_MAP[key])
    if key in PRESETS:
        return {"preset": key}
    upper = key.upper()
    if upper in THEMES:
        return {"theme": upper}
    return {"preset": DEFAULT_PRESET}
