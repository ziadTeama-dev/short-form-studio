import unittest

from modules.captions import CaptionEngine, build_config
from modules.captions.config import LAYOUT_STATIC_SENTENCE, PRESETS, THEMES
from modules.captions.selection import resolve_caption_selection


def _transcript(words):
    """words: list of (text, start, end)."""
    return [{
        "start": words[0][1], "duration": words[-1][2] - words[0][1],
        "text": " ".join(w[0] for w in words),
        "words": [{"word": w[0], "start": w[1], "end": w[2]} for w in words],
    }]


SENTENCE = [
    ("this", 0.0, 0.3), ("is", 0.3, 0.5), ("a", 0.5, 0.6),
    ("full", 0.6, 0.9), ("sentence", 0.9, 1.4), ("example.", 1.4, 1.9),
]


class TestSubtitlePresetExists(unittest.TestCase):
    def test_subtitle_is_a_real_preset(self):
        self.assertIn("subtitle", PRESETS)

    def test_subtitle_preset_uses_static_layout_and_no_pop(self):
        cfg = build_config(preset="subtitle")
        self.assertEqual(cfg.layout, LAYOUT_STATIC_SENTENCE)
        self.assertFalse(cfg.pop_animation)
        self.assertFalse(cfg.emphasis_enabled)


class TestStaticSentenceRendering(unittest.TestCase):
    """Confirms the actual rendered ASS output, not just config values:
    one event per card (not one per word), and every word using the exact
    same style codes -- the "no effects" part of the ask.
    """

    def test_full_phrase_renders_as_a_single_dialogue_event(self):
        cfg = build_config(preset="subtitle")
        result = CaptionEngine(cfg).build(_transcript(SENTENCE), 0.0, 4.0)
        dialogue_lines = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")]
        self.assertEqual(len(dialogue_lines), 1)

    def test_event_spans_from_first_word_to_after_last_word(self):
        cfg = build_config(preset="subtitle")
        result = CaptionEngine(cfg).build(_transcript(SENTENCE), 0.0, 4.0)
        line = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")][0]
        # "Dialogue: 0,START,END,..." -> split(",", 3) = ["Dialogue: 0", START, END, rest]
        parts = line.split(",", 3)
        start_ts, end_ts = parts[1], parts[2]
        self.assertEqual(start_ts, "0:00:00.00")
        # last word ends at 1.9, +0.6s hold pad = 2.5s
        self.assertEqual(end_ts, "0:00:02.50")

    def test_all_words_share_identical_style_codes(self):
        cfg = build_config(preset="subtitle")
        result = CaptionEngine(cfg).build(_transcript(SENTENCE), 0.0, 4.0)
        line = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")][0]
        # Every per-word "{\c...}" override block should be identical -- no
        # active-word color change, no pop/scale difference between words.
        # (The line also carries one leading "{\an2}" alignment tag, which
        # is a per-line positioning code, not a per-word style -- excluded.)
        import re
        overrides = [o for o in re.findall(r"\{[^}]*\}", line) if r"\c" in o]
        self.assertGreater(len(overrides), 1)
        self.assertEqual(len(set(overrides)), 1, f"expected identical styling per word, got {set(overrides)}")

    def test_all_text_words_present_in_output(self):
        cfg = build_config(preset="subtitle")
        result = CaptionEngine(cfg).build(_transcript(SENTENCE), 0.0, 4.0)
        line = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")][0]
        for word_text, _, _ in SENTENCE:
            self.assertIn(word_text, line)

    def test_multiple_cards_still_produce_one_event_each(self):
        # A long pause splits this into two cards; each should still be one event.
        words = [("first", 0.0, 0.4), ("card.", 0.4, 0.8), ("second", 3.0, 3.4), ("card.", 3.4, 3.8)]
        cfg = build_config(preset="subtitle")
        result = CaptionEngine(cfg).build(_transcript(words), 0.0, 6.0)
        dialogue_lines = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")]
        self.assertEqual(len(dialogue_lines), 2)


class TestSolidColorThemes(unittest.TestCase):
    def test_solid_themes_exist(self):
        for name in ("SOLID_WHITE", "SOLID_YELLOW", "SOLID_RED", "SOLID_BLUE", "SOLID_GREEN", "SOLID_BLACK"):
            self.assertIn(name, THEMES)

    def test_solid_theme_actually_changes_rendered_color(self):
        colors_seen = set()
        for theme in ("SOLID_WHITE", "SOLID_YELLOW", "SOLID_RED", "SOLID_BLUE"):
            cfg = build_config(preset="subtitle", theme=theme)
            result = CaptionEngine(cfg).build(_transcript(SENTENCE), 0.0, 4.0)
            line = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")][0]
            color_code = line.split(r"\c&H")[1][:8]
            colors_seen.add(color_code)
        self.assertEqual(len(colors_seen), 4, "each solid theme should render a distinct color")

    def test_explicit_text_color_override_also_works(self):
        cfg = build_config(preset="subtitle", text_color="#00FF00")
        result = CaptionEngine(cfg).build(_transcript(SENTENCE), 0.0, 4.0)
        line = [l for l in result.ass_text.splitlines() if l.startswith("Dialogue:")][0]
        self.assertIn(r"\c&H0000FF00&", line)


class TestNormalPresetBugFix(unittest.TestCase):
    """Before the fix, 'normal' was not a real preset key, so both the AI's
    own schema choice and the UI's "Normal" dropdown option silently
    resolved to 'viral' (full pop-animated captions) with no warning.
    """

    def test_normal_preset_no_longer_silently_becomes_viral(self):
        preset, layout = resolve_caption_selection("normal", None)
        self.assertNotEqual(preset, "viral")
        self.assertEqual(preset, "subtitle")
        self.assertEqual(layout, LAYOUT_STATIC_SENTENCE)

    def test_normal_layout_no_longer_silently_becomes_highlight_phrase(self):
        preset, layout = resolve_caption_selection("normal", "normal")
        self.assertEqual(layout, LAYOUT_STATIC_SENTENCE)

    def test_ai_choosing_normal_preset_is_respected(self):
        preset, layout = resolve_caption_selection("auto", None, ai_preset="normal")
        self.assertEqual(preset, "subtitle")
        self.assertEqual(layout, LAYOUT_STATIC_SENTENCE)

    def test_plain_alias_also_works(self):
        preset, layout = resolve_caption_selection("plain", None)
        self.assertEqual(preset, "subtitle")


class TestSingleActiveWordBugFix(unittest.TestCase):
    """Before the fix, the AI schema's "single_active_word" layout value
    never matched this module's LAYOUT_SINGLE_WORD ("single_word"), so it
    silently fell back to the chosen preset's own default layout instead --
    only coincidentally correct for the "cinematic" preset.
    """

    def test_single_active_word_resolves_to_single_word_layout(self):
        preset, layout = resolve_caption_selection("viral", "single_active_word")
        self.assertEqual(layout, "single_word")

    def test_via_ai_auto_selection(self):
        preset, layout = resolve_caption_selection(
            "auto", None, ai_preset="viral", ai_layout="single_active_word"
        )
        self.assertEqual(preset, "viral")
        self.assertEqual(layout, "single_word")

    def test_clean_preset_with_single_active_word(self):
        # Regression-sensitive case: "clean" defaults to rolling_words, so
        # this only passes if the alias is actually applied rather than
        # coincidentally matching a preset's default.
        preset, layout = resolve_caption_selection("clean", "single_active_word")
        self.assertEqual(layout, "single_word")


class TestSelectionRegressions(unittest.TestCase):
    """Existing (pre-fix) behavior that must remain unchanged."""

    def test_ai_auto_respects_explicit_ai_choices(self):
        preset, layout = resolve_caption_selection("auto", None, ai_preset="viral", ai_layout="highlight_phrase")
        self.assertEqual((preset, layout), ("viral", "highlight_phrase"))

    def test_manual_preset_with_auto_layout_uses_preset_default(self):
        preset, layout = resolve_caption_selection("clean", None)
        self.assertEqual((preset, layout), ("clean", "rolling_words"))

    def test_manual_preset_and_manual_layout(self):
        preset, layout = resolve_caption_selection("cinematic", "rolling_words")
        self.assertEqual((preset, layout), ("cinematic", "rolling_words"))

    def test_unknown_preset_falls_back_to_viral(self):
        preset, layout = resolve_caption_selection("totally_fake_preset", None)
        self.assertEqual(preset, "viral")

    def test_unknown_layout_falls_back_to_preset_default(self):
        preset, layout = resolve_caption_selection("viral", "totally_fake_layout")
        self.assertEqual(layout, "highlight_phrase")

    def test_manual_preset_ignores_ai_layout_suggestion(self):
        # If the user manually picks a preset but leaves layout on auto, the
        # AI's layout suggestion (which was tuned for a *different* preset
        # in the auto/auto case) must not leak through.
        preset, layout = resolve_caption_selection("clean", None, ai_preset="viral", ai_layout="highlight_phrase")
        self.assertEqual((preset, layout), ("clean", "rolling_words"))


if __name__ == "__main__":
    unittest.main()
