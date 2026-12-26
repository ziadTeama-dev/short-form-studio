from __future__ import annotations
from .config import (
    PRESETS, LAYOUT_CENTERED_WORD_POP, LAYOUT_HIGHLIGHT_PHRASE, LAYOUT_ROLLING_WORDS,
    LAYOUT_SINGLE_WORD, LAYOUT_STATIC_SENTENCE,
)

PRESET_DEFAULT_LAYOUTS = {
    'viral': LAYOUT_HIGHLIGHT_PHRASE,
    'clean': LAYOUT_ROLLING_WORDS,
    'podcast': LAYOUT_HIGHLIGHT_PHRASE,
    'cinematic': LAYOUT_SINGLE_WORD,
    'high_energy': LAYOUT_CENTERED_WORD_POP,
    'subtitle': LAYOUT_STATIC_SENTENCE,
}
ALLOWED_LAYOUTS = {
    LAYOUT_HIGHLIGHT_PHRASE, LAYOUT_ROLLING_WORDS, LAYOUT_CENTERED_WORD_POP,
    LAYOUT_SINGLE_WORD, LAYOUT_STATIC_SENTENCE,
}

# Friendly/legacy names mapped to their real preset or layout.
#
# 'normal'/'plain' used to be treated as if they were real preset and layout
# values, but no such preset or layout ever existed -- modules.gemini_analyzer's
# ViralSegment schema even lists "normal" as a valid caption_preset AND
# caption_layout the AI can choose, and the app's own UI offered "Normal" as
# a preset and layout option. Both silently fell back to the 'viral' preset's
# defaults (see the pre-fix code: `if selected_preset not in PRESETS:
# selected_preset = 'viral'` -- 'normal' was never in PRESETS), discarding
# the AI's or the user's actual choice without any error or warning. They
# now resolve to 'subtitle' (LAYOUT_STATIC_SENTENCE): full sentence visible
# at once, no per-word color change or pop animation.
#
# 'single_active_word' is the literal value modules.gemini_analyzer's schema
# uses for this layout, which never matched this module's own
# LAYOUT_SINGLE_WORD ('single_word') -- so an AI clip that explicitly chose
# a single-active-word layout had that choice silently discarded back to
# whichever layout its chosen preset defaults to, unless that preset's
# default already happened to be single_word (only true for 'cinematic').
_PRESET_ALIASES = {'normal': 'subtitle', 'plain': 'subtitle'}
_LAYOUT_ALIASES = {
    'normal': LAYOUT_STATIC_SENTENCE, 'plain': LAYOUT_STATIC_SENTENCE,
    'single_active_word': LAYOUT_SINGLE_WORD,
}


def resolve_caption_selection(requested_preset: str = 'auto', requested_layout: str | None = None,
                              ai_preset: str | None = None, ai_layout: str | None = None) -> tuple[str, str]:
    preset_auto = str(requested_preset or 'auto').strip().lower() == 'auto'
    layout_auto = requested_layout in (None, '', 'auto')
    selected_preset = (str(ai_preset or 'viral').strip().lower() if preset_auto else str(requested_preset).strip().lower())
    selected_preset = _PRESET_ALIASES.get(selected_preset, selected_preset)
    if selected_preset not in PRESETS:
        selected_preset = 'viral'
    if layout_auto:
        raw_layout = str(ai_layout).strip().lower() if (preset_auto and ai_layout) else None
        selected_layout = _LAYOUT_ALIASES.get(raw_layout, raw_layout) if raw_layout else PRESET_DEFAULT_LAYOUTS[selected_preset]
    else:
        selected_layout = str(requested_layout).strip().lower()
        selected_layout = _LAYOUT_ALIASES.get(selected_layout, selected_layout)
    if selected_layout not in ALLOWED_LAYOUTS:
        selected_layout = PRESET_DEFAULT_LAYOUTS[selected_preset]
    return selected_preset, selected_layout
