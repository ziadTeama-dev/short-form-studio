"""Tests for the modules.captions package (word-by-word caption engine).

Covers: word timestamp processing, active-word detection, caption
segmentation, line wrapping, safe-zone positioning, emphasis detection,
animation timing, missing timestamps, RTL languages, long captions, very
fast speech, very slow speech, and one end-to-end render through the real
FFmpeg pipeline.
"""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

from modules.captions import (
    CaptionConfig,
    CaptionEngine,
    CaptionSegmenter,
    EmphasisDetector,
    Word,
    WordTimestampProcessor,
    build_caption_ass,
    build_config,
    resolve_style_name,
)
from modules.captions.animator import pop_transform_tag
from modules.captions.config import (
    LAYOUT_CENTERED_WORD_POP,
    LAYOUT_HIGHLIGHT_PHRASE,
    LAYOUT_ROLLING_WORDS,
    LAYOUT_SINGLE_WORD,
)
from modules.captions.layout_engine import CaptionLayoutEngine, wrap_words
from modules.captions.segmenter import CaptionCard
from modules.captions.style_engine import CaptionStyleEngine, WordState, hex_to_ass


def _words(*specs: tuple[str, float, float]) -> list[Word]:
    return [Word(text, start, end) for text, start, end in specs]


class WordTimestampProcessingTests(unittest.TestCase):
    def test_real_word_timestamps_are_used_when_present(self):
        transcript = [{
            "start": 0.0, "duration": 1.0, "text": "hello world",
            "words": [{"word": "hello", "start": 0.0, "end": 0.4}, {"word": "world", "start": 0.4, "end": 0.9}],
        }]
        words = WordTimestampProcessor().process(transcript, 0.0, 2.0)
        self.assertEqual([w.text for w in words], ["hello", "world"])
        self.assertFalse(any(w.estimated for w in words))
        self.assertTrue(all(w.timing_source == "word-level" for w in words))
        self.assertAlmostEqual(words[1].start, 0.4)

    def test_falls_back_to_estimated_timing_without_words(self):
        transcript = [{"start": 0.0, "duration": 1.0, "text": "hello there friend"}]
        words = WordTimestampProcessor().process(transcript, 0.0, 2.0)
        self.assertEqual(len(words), 3)
        self.assertTrue(all(w.estimated for w in words))
        self.assertTrue(all(w.timing_source == "cue-estimate" for w in words))
        # even split across the 1.0s cue
        self.assertAlmostEqual(words[0].duration, 1.0 / 3, places=3)

    def test_partial_word_list_falls_back_to_estimate(self):
        # Only 1 of 4 tokens has a real timestamp -> too unreliable, use estimate.
        transcript = [{
            "start": 0.0, "duration": 2.0, "text": "one two three four",
            "words": [{"word": "one", "start": 0.0, "end": 0.2}],
        }]
        words = WordTimestampProcessor().process(transcript, 0.0, 3.0)
        self.assertEqual(len(words), 4)
        self.assertTrue(all(w.estimated for w in words))

    def test_clips_to_requested_window(self):
        transcript = [{"start": 0.0, "duration": 4.0, "text": "a b c d"}]
        words = WordTimestampProcessor().process(transcript, 1.0, 2.0)
        self.assertTrue(all(1.0 <= w.start < 2.0 + 1e-6 for w in words))


class ActiveWordDetectionTests(unittest.TestCase):
    def test_active_word_gets_highlighted_when_speaking_window_matches(self):
        transcript = [{
            "start": 0.0, "duration": 1.0, "text": "this is crazy",
            "words": [
                {"word": "this", "start": 0.0, "end": 0.2},
                {"word": "is", "start": 0.2, "end": 0.35},
                {"word": "crazy", "start": 0.35, "end": 0.8},
            ],
        }]
        result = build_caption_ass(transcript, 0.0, 1.0, style="viral")
        # Every word has its own active timing event; optional hold events may
        # preserve the phrase during pauses.
        self.assertGreaterEqual(result.ass_text.count("Dialogue:"), 3)
        # The active event must end at the word's actual end; the following
        # hold event may preserve the phrase without active styling.
        self.assertIn("0:00:00.35,0:00:00.80", result.ass_text)
        self.assertNotIn("0:00:00.35,0:00:01.00", result.ass_text)

    def test_active_word_uses_configured_active_color(self):
        transcript = [{
            "start": 0.0, "duration": 1.0, "text": "hello",
            "words": [{"word": "hello", "start": 0.0, "end": 0.5}],
        }]
        cfg = build_config(preset="viral", active_word_color="#123456")
        engine = CaptionEngine(cfg)
        result = engine.build(transcript, 0.0, 1.0)
        expected_color = hex_to_ass("#123456")
        self.assertIn(expected_color, result.ass_text)


class SegmentationTests(unittest.TestCase):
    def test_words_group_into_cards_respecting_max_words(self):
        words = _words(*[(f"w{i}", i * 0.2, i * 0.2 + 0.15) for i in range(10)])
        seg = CaptionSegmenter(max_words_per_card=4, max_chars_per_card=999, pause_break_seconds=5.0)
        cards = seg.segment(words)
        self.assertTrue(all(len(c.words) <= 4 for c in cards))
        self.assertEqual(sum(len(c.words) for c in cards), 10)

    def test_pause_forces_a_new_card(self):
        words = _words(("hello", 0.0, 0.3), ("there", 0.3, 0.6), ("friend", 2.0, 2.3))
        seg = CaptionSegmenter(max_words_per_card=10, max_chars_per_card=999, pause_break_seconds=0.5)
        cards = seg.segment(words)
        self.assertEqual(len(cards), 2)
        self.assertEqual([w.text for w in cards[0].words], ["hello", "there"])
        self.assertEqual([w.text for w in cards[1].words], ["friend"])

    def test_sentence_end_punctuation_closes_a_card(self):
        words = _words(("Great.", 0.0, 0.3), ("Now", 0.3, 0.6), ("what?", 0.6, 0.9))
        seg = CaptionSegmenter(max_words_per_card=10, max_chars_per_card=999, pause_break_seconds=5.0)
        cards = seg.segment(words)
        self.assertEqual(len(cards), 2)
        self.assertEqual(cards[0].words[-1].text, "Great.")

    def test_no_awkward_two_word_split_when_natural_grouping_fits(self):
        # "I started building" should stay together rather than orphaning "building".
        words = _words(("I", 0.0, 0.15), ("started", 0.15, 0.5), ("building", 0.5, 0.9))
        seg = CaptionSegmenter(max_words_per_card=10, max_chars_per_card=999, pause_break_seconds=5.0)
        cards = seg.segment(words)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].text, "I started building")


class LineWrappingTests(unittest.TestCase):
    def test_wraps_within_max_words_and_chars(self):
        words = _words(*[(w, i, i + 0.5) for i, w in enumerate(["one", "two", "three", "four", "five"])])
        lines = wrap_words(words, max_words_per_line=2, max_chars_per_line=99, max_lines=3)
        self.assertTrue(all(len(line) <= 2 for line in lines))

    def test_rebalances_a_stranded_last_word(self):
        # "I started building momentum" with max 3/line would strand "momentum" alone;
        # the rebalance pass should pull a word down instead.
        words = _words(("I", 0, 1), ("started", 0, 1), ("building", 0, 1), ("momentum", 0, 1))
        lines = wrap_words(words, max_words_per_line=3, max_chars_per_line=99, max_lines=2)
        self.assertEqual(len(lines), 2)
        self.assertGreaterEqual(len(lines[-1]), 2)  # not stranded alone

    def test_never_exceeds_max_lines(self):
        words = _words(*[(f"word{i}", i, i + 0.5) for i in range(20)])
        lines = wrap_words(words, max_words_per_line=2, max_chars_per_line=99, max_lines=2)
        self.assertLessEqual(len(lines), 2)

    def test_punctuation_stays_attached_to_its_word(self):
        words = _words(("WHAT?!", 0, 1))
        lines = wrap_words(words, max_words_per_line=4, max_chars_per_line=99, max_lines=2)
        self.assertEqual(lines[0][0].text, "WHAT?!")


class SafeZonePositioningTests(unittest.TestCase):
    def test_bottom_position_respects_platform_margin_floor(self):
        cfg = build_config(preset="viral", safe_margin_bottom=50)
        layout = CaptionLayoutEngine(cfg)
        card = CaptionCard(_words(("hi", 0, 1)))
        result = layout.layout_card(card, platform_margin_v=660)
        self.assertEqual(result.margin_v, 660)  # platform's conservative safe zone wins

    def test_bottom_position_respects_config_floor_when_larger(self):
        cfg = build_config(preset="viral", safe_margin_bottom=800)
        layout = CaptionLayoutEngine(cfg)
        card = CaptionCard(_words(("hi", 0, 1)))
        result = layout.layout_card(card, platform_margin_v=200)
        self.assertEqual(result.margin_v, 800)

    def test_top_and_middle_positions_use_distinct_alignment_codes(self):
        for position, expected_alignment in [("bottom_center", 2), ("middle_center", 5), ("top_center", 8)]:
            cfg = build_config(preset="viral", position=position)
            layout = CaptionLayoutEngine(cfg)
            card = CaptionCard(_words(("hi", 0, 1)))
            result = layout.layout_card(card)
            self.assertEqual(result.alignment, expected_alignment)


class EmphasisDetectionTests(unittest.TestCase):
    def test_detects_numbers_and_currency(self):
        d = EmphasisDetector()
        self.assertTrue(d.score("$10,000").is_emphasis)
        self.assertTrue(d.score("50%").is_emphasis)
        self.assertTrue(d.score("3").is_emphasis)

    def test_detects_allcaps_regardless_of_language(self):
        d = EmphasisDetector()
        self.assertTrue(d.score("ONE").is_emphasis)
        self.assertFalse(d.score("I").is_emphasis)  # single letter, not a real signal

    def test_detects_power_and_emotion_words(self):
        d = EmphasisDetector()
        self.assertTrue(d.score("incredible").is_emphasis)
        self.assertTrue(d.score("terrified").is_emphasis)
        self.assertFalse(d.score("the").is_emphasis)

    def test_can_be_disabled(self):
        d = EmphasisDetector(enabled=False)
        self.assertFalse(d.score("$10,000").is_emphasis)

    def test_non_english_only_uses_language_agnostic_signals(self):
        d = EmphasisDetector()
        self.assertFalse(d.score("incredible", language="es").is_emphasis)
        self.assertTrue(d.score("$500", language="es").is_emphasis)


class AnimationTimingTests(unittest.TestCase):
    def test_pop_animation_produces_transform_tag(self):
        cfg = build_config(preset="viral")
        tag = pop_transform_tag(cfg)
        self.assertIn("\\t(0,", tag)
        self.assertIn("\\fscx", tag)

    def test_disabling_pop_animation_gives_static_scale(self):
        cfg = build_config(preset="viral", pop_animation=False)
        tag = pop_transform_tag(cfg)
        self.assertNotIn("\\t(", tag)
        self.assertIn("\\fscx", tag)

    def test_overshoot_peak_exceeds_resting_scale(self):
        cfg = build_config(preset="viral", active_word_scale=1.10, pop_overshoot=1.20, pop_start_scale=0.85)
        tag = pop_transform_tag(cfg)
        # peak (132) should be greater than resting target (110)
        self.assertIn("132", tag)
        self.assertIn("110", tag)


class MissingTimestampTests(unittest.TestCase):
    def test_empty_transcript_produces_no_events(self):
        result = build_caption_ass([], 0.0, 3.0, style="viral")
        self.assertEqual(result.ass_text.count("Dialogue:"), 0)

    def test_none_transcript_does_not_crash(self):
        result = build_caption_ass(None, 0.0, 3.0, style="viral")
        self.assertEqual(result.ass_text.count("Dialogue:"), 0)

    def test_malformed_entries_are_skipped_not_fatal(self):
        transcript = [{"text": "no start or duration"}, {"start": "bad", "duration": "bad", "text": "oops"}, {"start": 0.0, "duration": 1.0, "text": "ok word"}]
        result = build_caption_ass(transcript, 0.0, 3.0, style="viral")
        self.assertGreater(result.word_count, 0)

    def test_overlapping_word_timestamps_are_repaired_to_monotonic(self):
        transcript = [{
            "start": 0.0, "duration": 1.0, "text": "fast words",
            "words": [{"word": "fast", "start": 0.1, "end": 0.1}, {"word": "words", "start": 0.1, "end": 0.1}],
        }]
        words = WordTimestampProcessor().process(transcript, 0.0, 1.0)
        self.assertLess(words[0].start, words[1].start)


class RTLLanguageTests(unittest.TestCase):
    def test_arabic_transcript_does_not_crash_and_preserves_word_order(self):
        transcript = [{"start": 0.0, "duration": 2.0, "text": "هذا هو أفضل شيء"}]
        result = build_caption_ass(transcript, 0.0, 2.5, style="viral", language="ar")
        self.assertGreater(result.ass_text.count("Dialogue:"), 0)
        # Logical order must be preserved in the ASS text; libass/fribidi handles visual reordering.
        first_word = "هذا"
        self.assertIn(first_word, result.ass_text)

    def test_rtl_flag_detected_from_language_code(self):
        cfg = build_config(preset="viral", language="ar")
        self.assertTrue(cfg.is_rtl)
        cfg_en = build_config(preset="viral", language="en")
        self.assertFalse(cfg_en.is_rtl)

    def test_hebrew_and_farsi_also_flagged_rtl(self):
        self.assertTrue(build_config(language="he").is_rtl)
        self.assertTrue(build_config(language="fa").is_rtl)


class LongCaptionTests(unittest.TestCase):
    def test_long_sentence_is_split_into_multiple_cards(self):
        text = " ".join(f"word{i}" for i in range(30))
        transcript = [{"start": 0.0, "duration": 10.0, "text": text}]
        result = build_caption_ass(transcript, 0.0, 12.0, style="viral")
        self.assertGreater(len(result.cards), 1)

    def test_extremely_long_single_word_does_not_crash(self):
        transcript = [{"start": 0.0, "duration": 2.0, "text": "pneumonoultramicroscopicsilicovolcanoconiosis is real"}]
        result = build_caption_ass(transcript, 0.0, 2.0, style="viral")
        self.assertGreater(result.ass_text.count("Dialogue:"), 0)


class FastSpeechTests(unittest.TestCase):
    def test_very_fast_speech_still_produces_one_event_per_word(self):
        # 10 words crammed into 0.5s (auctioneer-fast).
        specs = [(f"w{i}", i * 0.05, i * 0.05 + 0.04) for i in range(10)]
        transcript = [{
            "start": 0.0, "duration": 0.5, "text": " ".join(s[0] for s in specs),
            "words": [{"word": w, "start": s, "end": e} for w, s, e in specs],
        }]
        engine = CaptionEngine(build_config(preset="viral", debug=True))
        result = engine.build(transcript, 0.0, 1.0)
        self.assertEqual(len(result.debug_events), 10)


class SlowSpeechTests(unittest.TestCase):
    def test_very_slow_speech_keeps_words_readable_and_separate(self):
        specs = [("Take", 0.0, 1.5), ("your", 2.0, 3.2), ("time", 4.0, 5.5)]
        transcript = [{
            "start": 0.0, "duration": 6.0, "text": " ".join(s[0] for s in specs),
            "words": [{"word": w, "start": s, "end": e} for w, s, e in specs],
        }]
        engine = CaptionEngine(build_config(preset="viral", debug=True))
        result = engine.build(transcript, 0.0, 6.0)
        self.assertEqual(len(result.debug_events), 3)
        # The gaps between these words (0.5s+) exceed the default pause
        # threshold, so each word correctly gets its own card rather than
        # being falsely grouped with a distant word.
        self.assertEqual(len(result.cards), 3)


class ConfigAndPresetTests(unittest.TestCase):
    def test_all_presets_build_valid_configs(self):
        from modules.captions.config import PRESETS

        for name in PRESETS:
            cfg = build_config(preset=name)
            self.assertIsInstance(cfg, CaptionConfig)
            self.assertEqual(cfg.preset, name)

    def test_legacy_style_names_map_to_presets(self):
        for legacy in ["bold", "highlight", "minimal", "elegant"]:
            kwargs = resolve_style_name(legacy)
            cfg = build_config(**kwargs)
            self.assertIsInstance(cfg, CaptionConfig)

    def test_unknown_style_name_falls_back_gracefully(self):
        kwargs = resolve_style_name("totally_made_up_style_xyz")
        cfg = build_config(**kwargs)
        self.assertEqual(cfg.preset, "viral")

    def test_preset_accent_color_survives_theme_merge(self):
        # Regression test: podcast preset explicitly sets a yellow accent on
        # top of the CLEAN_WHITE theme; the theme must not clobber it.
        cfg = build_config(preset="podcast")
        self.assertEqual(cfg.active_word_color, "#FFD400")

    def test_explicit_theme_overrides_preset_accent(self):
        cfg = build_config(preset="podcast", theme="NEON")
        self.assertEqual(cfg.theme, "NEON")
        self.assertEqual(cfg.active_word_color, "#39FF14")


class StyleEngineTests(unittest.TestCase):
    def test_hex_to_ass_round_trip_channel_order(self):
        # #FFD400 -> BGR order with 00 alpha prefix
        self.assertEqual(hex_to_ass("#FFD400"), "&H0000D4FF&")

    def test_word_override_differs_by_state(self):
        cfg = build_config(preset="viral")
        engine = CaptionStyleEngine(cfg)
        normal = engine.word_override(WordState.NORMAL)
        active = engine.word_override(WordState.ACTIVE)
        self.assertNotEqual(normal, active)


class LayoutStyleCoverageTests(unittest.TestCase):
    def test_all_four_layouts_render_without_crashing(self):
        transcript = [{
            "start": 0.0, "duration": 2.0, "text": "this is a quick test sentence",
            "words": [
                {"word": "this", "start": 0.0, "end": 0.2}, {"word": "is", "start": 0.2, "end": 0.3},
                {"word": "a", "start": 0.3, "end": 0.35}, {"word": "quick", "start": 0.35, "end": 0.6},
                {"word": "test", "start": 0.6, "end": 0.85}, {"word": "sentence", "start": 0.85, "end": 1.3},
            ],
        }]
        for layout in [LAYOUT_HIGHLIGHT_PHRASE, LAYOUT_ROLLING_WORDS, LAYOUT_SINGLE_WORD, LAYOUT_CENTERED_WORD_POP]:
            result = build_caption_ass(transcript, 0.0, 2.0, preset="viral", layout=layout)
            self.assertGreater(result.ass_text.count("Dialogue:"), 0, msg=f"layout={layout} produced no events")


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not available in this environment")
class EndToEndRenderTests(unittest.TestCase):
    """Builds a synthetic source video and burns real word-by-word captions
    into it through the actual FFmpeg `subtitles` filter — the same code
    path `process_clip` uses — and checks the result is a valid video.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = Path("/tmp/caption_e2e_test")
        cls.tmp_dir.mkdir(parents=True, exist_ok=True)
        cls.base_video = cls.tmp_dir / "base.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x202020:s=1080x1920:d=2:r=24",
                "-f", "lavfi", "-i", "sine=frequency=220:duration=2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", "2",
                str(cls.base_video),
            ],
            check=True, capture_output=True,
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_word_by_word_captions_burn_in_successfully(self):
        transcript = [{
            "start": 0.0, "duration": 1.8, "text": "this is a real test",
            "words": [
                {"word": "this", "start": 0.0, "end": 0.3}, {"word": "is", "start": 0.3, "end": 0.5},
                {"word": "a", "start": 0.5, "end": 0.6}, {"word": "real", "start": 0.6, "end": 0.9},
                {"word": "test", "start": 0.9, "end": 1.3},
            ],
        }]
        result = build_caption_ass(transcript, 0.0, 2.0, style="viral")
        ass_path = self.tmp_dir / "captions.ass"
        ass_path.write_text(result.ass_text, encoding="utf-8-sig")

        out_path = self.tmp_dir / "captioned.mp4"
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(self.base_video),
                "-vf", f"subtitles='{ass_path}'",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "copy",
                str(out_path),
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()


class TimestampFormattingTests(unittest.TestCase):
    def test_ass_timestamp_carries_at_minute_boundary(self):
        from modules.captions.renderer import _fmt_ass_time
        self.assertEqual(_fmt_ass_time(59.9999), "0:01:00.00")
        self.assertEqual(_fmt_ass_time(3599.9999), "1:00:00.00")
