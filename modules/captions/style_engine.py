"""CaptionStyleEngine — turns a CaptionConfig into ASS style primitives.

Two outputs:
    * `base_style_line()` — one "[V4+ Styles]" Style: line, the style every
      Dialogue event references by name.
    * `word_override(state)` — an inline ASS override-tag string
      (e.g. "{\\c&H00D4FF&\\bord7}") applied around an individual word run to
      express its NORMAL / EMPHASIS / ACTIVE visual state. Animation
      (\\t transforms for the pop effect) is layered on top by the animator.
"""
from __future__ import annotations

import re
from enum import Enum
from functools import lru_cache

from .config import CaptionConfig

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


def hex_to_ass(hex_color: str, opacity: float = 1.0) -> str:
    """Convert a "#RRGGBB"/"#RRGGBBAA" web color into an ASS "&HAABBGGRR&"
    color code. ASS alpha is inverted: 00 = fully opaque, FF = fully
    transparent. `opacity` (0..1, 1 = opaque) is combined with any alpha
    already present in an 8-digit hex value.
    """
    match = _HEX_RE.match(hex_color.strip())
    if not match:
        return "&H00FFFFFF&"
    value = match.group(1)
    r, g, b = value[0:2], value[2:4], value[4:6]
    alpha_hex = value[6:8] if len(value) == 8 else "00"
    src_alpha = 255 - int(alpha_hex, 16)  # convert ASS-style stored alpha back to normal alpha if present
    effective_alpha = max(0.0, min(1.0, opacity)) * (src_alpha / 255.0 if len(value) == 8 else 1.0)
    ass_alpha = int(round((1.0 - effective_alpha) * 255))
    return f"&H{ass_alpha:02X}{b.upper()}{g.upper()}{r.upper()}&"


class WordState(str, Enum):
    NORMAL = "normal"
    EMPHASIS = "emphasis"
    ACTIVE = "active"


class CaptionStyleEngine:
    def __init__(self, config: CaptionConfig):
        self.config = config

    # -- font ----------------------------------------------------------
    def resolved_font(self) -> tuple[str, int, float]:
        """Return (font_family, ass_bold_flag, effective_stroke_width).

        Font *weight* in ASS is only binary (regular/bold); we ask for the
        bold face via the Bold flag for weight >= 700 (fontconfig will
        substitute the closest match if the exact family isn't installed —
        the same graceful-fallback behavior the legacy "elegant" style
        already relied on) and nudge the stroke width up slightly for very
        heavy requested weights (800+) so "Black"/"ExtraBold" still reads as
        visually heavier even without that literal font file present.
        """
        cfg = self.config
        bold = 1 if cfg.font_weight >= 700 else 0
        stroke = cfg.stroke_width
        if cfg.font_weight >= 800:
            stroke += 1.0
        return cfg.font_family, bold, stroke

    # -- base style ------------------------------------------------------
    def base_style_line(self, name: str = "Default") -> str:
        cfg = self.config
        font, bold, stroke = self.resolved_font()
        primary = hex_to_ass(cfg.text_color, cfg.opacity)
        outline = hex_to_ass(cfg.stroke_color, 1.0)
        shadow_depth = cfg.shadow_strength if cfg.shadow else 0.0
        spacing = round(cfg.letter_spacing, 2)
        # Alignment/MarginV are supplied per-event by the renderer (they can
        # vary per layout style), so the base style uses safe bottom-center
        # defaults that are always overridden by the Dialogue's own margins.
        fields = [
            name, font, str(cfg.font_size), primary, primary, outline, "&H00000000",
            str(bold), "0", "0", "0", "100", "100", str(spacing), "0", "1",
            str(stroke), str(shadow_depth), "2", "50", "50", str(cfg.safe_margin_bottom), "1",
        ]
        return "Style: " + ",".join(fields)

    # -- per-word override -------------------------------------------------
    def word_override(self, state: WordState) -> str:
        cfg = self.config
        font, _bold, stroke = self.resolved_font()

        if state is WordState.ACTIVE:
            color = hex_to_ass(cfg.active_word_color, cfg.opacity)
            bord = stroke + 1.0
        elif state is WordState.EMPHASIS:
            color = hex_to_ass(cfg.emphasis_word_color, cfg.opacity)
            bord = stroke + 0.5
        else:
            color = hex_to_ass(cfg.text_color, cfg.opacity)
            bord = stroke

        codes = [f"\\c{color}", f"\\bord{bord:.1f}"]
        if cfg.shadow:
            shadow_depth = cfg.shadow_strength + (1.0 if state is WordState.ACTIVE else 0.0)
            codes.append(f"\\shad{shadow_depth:.1f}")
        if cfg.glow and state in (WordState.ACTIVE, WordState.EMPHASIS):
            codes.append(f"\\blur{cfg.glow_strength / 3.0:.1f}")
        return "{" + "".join(codes) + "}"
