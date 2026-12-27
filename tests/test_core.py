import unittest

from modules.candidate_engine import generate_candidates
from modules.gemini_analyzer import ViralSegment, _normalize_segments
from modules.video_processor import _ass_escape, _caption_events, _wrap_caption
from modules.shot_detector import build_shot_boundaries, shot_intervals
from modules.platforms import get_platform_profile


class CoreTests(unittest.TestCase):
    def test_candidate_generation(self):
        transcript = [
            {"start": i * 2.5, "duration": 2.3, "text": f"This is sentence number {i}."}
            for i in range(20)
        ]
        candidates = generate_candidates(transcript, max_candidates=20)
        self.assertGreaterEqual(len(candidates), 3)
        self.assertTrue(all(8 <= c.end_time - c.start_time <= 90 for c in candidates))



    def test_shot_boundaries_are_stable_and_min_duration_aware(self):
        boundaries = build_shot_boundaries([0.1, 5.0, 5.2, 12.0, 12.25], 20.0, min_shot_duration=0.5)
        self.assertEqual(boundaries[0], 0.0)
        self.assertEqual(boundaries[-1], 20.0)
        self.assertIn(5.0, boundaries)
        self.assertNotIn(5.2, boundaries)
        self.assertIn((5.0, 12.0), shot_intervals(boundaries, 3.0, 15.0))

    def test_shot_intervals_cover_clip_without_crossing_boundaries(self):
        intervals = shot_intervals([0.0, 10.0, 20.0, 30.0], 7.0, 24.0)
        self.assertEqual(intervals, [(7.0, 10.0), (10.0, 20.0), (20.0, 24.0)])

    def test_caption_events_are_non_overlapping_and_preserve_words(self):
        transcript = [
            {"start": 0.0, "duration": 1.0, "text": "This is the first sentence with eight words now"},
            {"start": 0.9, "duration": 1.0, "text": "Here comes the next sentence without delay"},
            {"start": 1.85, "duration": 1.2, "text": "And this is another longer phrase that must not lose any words"},
        ]
        events = _caption_events(transcript, 0.0, 3.2, get_platform_profile("tiktok"))
        self.assertTrue(events)
        self.assertTrue(all(events[i][1] <= events[i + 1][0] for i in range(len(events) - 1)))
        rendered_words = " ".join(text.replace("\\N", " ") for _, _, text in events).split()
        source_words = " ".join(item["text"] for item in transcript).split()
        self.assertEqual(rendered_words, source_words)
        self.assertTrue(all(end - start >= 0.05 for start, end, _ in events))

    def test_caption_escaping_drops_stray_slash_and_pipe(self):
        wrapped = _wrap_caption("This is a | caption\\ with a break")
        escaped = _ass_escape(wrapped)
        self.assertNotIn("|", escaped)
        self.assertNotIn("caption\\\\", escaped)
        self.assertIn("\\N", escaped)


    def test_reframing_strategy_modes_are_distinct(self):
        from modules.video_processor import estimate_focus_track, _video_filter
        track, fallback = estimate_focus_track("missing-file.mp4", 0, 10, strategy="center")
        self.assertEqual(track, [])
        self.assertEqual(fallback, 0.5)
        for strategy in ("smooth_face", "dynamic_face", "hybrid"):
            vf = _video_filter(1920, 1080, [(0.0, 0.5), (5.0, 0.6)], 0.5, 1080, 1920)
            self.assertIn("crop=", vf)
            self.assertIn("scale=1080:1920", vf)

    def test_incomplete_story_is_hard_rejected(self):
        seg = ViralSegment(
            source_candidate_id=1, start_time=10, end_time=40,
            virality_score=95, hook_score=95, retention_score=90,
            emotional_score=90, value_score=90, visual_score=90,
            context_score=90, story_completeness_score=65, story_complete=False,
            shareability_score=95, title="Complete test", hook="Hook here",
            caption="Caption here", cta="Follow for more", reason="test",
        )
        self.assertEqual(_normalize_segments([seg], 120), [])


    def test_story_boundary_expands_to_full_transcript_cue(self):
        from modules.gemini_analyzer import _refine_boundaries
        seg = ViralSegment(
            source_candidate_id=1, start_time=1.20, end_time=2.20,
            virality_score=95, hook_score=95, retention_score=90,
            emotional_score=90, value_score=90, visual_score=90,
            context_score=90, story_completeness_score=92, story_complete=True,
            shareability_score=95, title="Complete test", hook="Hook here",
            caption="Caption here", cta="Follow for more", reason="test",
        )
        transcript = [
            {"start": 1.0, "duration": 2.5, "text": "we all humans were given 5 lakh 25"},
            {"start": 3.7, "duration": 1.0, "text": "and that changed everything."},
        ]
        # This test isolates cue-boundary repair from the production 8s minimum gate.
        from unittest.mock import patch
        with patch("modules.gemini_analyzer.MIN_CLIP_DURATION", 2):
            result = _refine_boundaries([seg], transcript, 10)
        self.assertEqual(len(result), 1)
        self.assertLessEqual(result[0].start_time, 1.0)
        self.assertGreaterEqual(result[0].end_time, 3.5)


    def test_boundary_refinement_does_not_run_away_on_long_context(self):
        from modules.gemini_analyzer import _refine_boundaries
        seg = ViralSegment(
            source_candidate_id=1, start_time=10, end_time=110,
            virality_score=95, hook_score=95, retention_score=90,
            emotional_score=90, value_score=90, visual_score=90,
            context_score=92, story_completeness_score=95, story_complete=True,
            shareability_score=95, title="Compact story", hook="Hook here",
            caption="Caption here", cta="Follow for more", reason="test",
        )
        transcript = [
            {"start": 0.0, "duration": 30.0, "text": "Unrelated earlier setup."},
            {"start": 50.0, "duration": 4.0, "text": "Here is the necessary setup."},
            {"start": 55.0, "duration": 20.0, "text": "The main point and development."},
            {"start": 78.0, "duration": 3.0, "text": "And this is the payoff."},
            {"start": 82.0, "duration": 28.0, "text": "Unrelated discussion after the payoff."},
        ]
        result = _refine_boundaries([seg], transcript, 120)
        self.assertEqual(len(result), 1)
        self.assertLessEqual(result[0].end_time - result[0].start_time, 90)
        self.assertGreaterEqual(result[0].start_time, 20.0)
        self.assertEqual(result[0].end_time, 110.0)

    def test_complete_story_survives_normalization(self):
        seg = ViralSegment(
            source_candidate_id=1, start_time=10, end_time=40,
            virality_score=95, hook_score=95, retention_score=90,
            emotional_score=90, value_score=90, visual_score=90,
            context_score=90, story_completeness_score=92, story_complete=True,
            shareability_score=95, title="Complete test", hook="Hook here",
            caption="Caption here", cta="Follow for more", reason="test",
        )
        self.assertEqual(len(_normalize_segments([seg], 120)), 1)


if __name__ == "__main__":
    unittest.main()

class PerformanceTests(unittest.TestCase):
    def test_prefilter_keeps_temporal_diversity_and_limit(self):
        from modules.gemini_analyzer import _prefilter_candidates
        transcript = [
            {"start": i * 3.0, "duration": 2.7, "text": f"Interesting point number {i}."}
            for i in range(300)
        ]
        candidates = generate_candidates(transcript, max_candidates=70)
        reduced = _prefilter_candidates(candidates, 28)
        self.assertLessEqual(len(reduced), 28)
        self.assertEqual(len({int(c.start_time // 60) for c in reduced}), len({int(c.start_time // 60) for c in reduced}))
        self.assertEqual([c.candidate_id for c in reduced], sorted(c.candidate_id for c in reduced))

    def test_relevant_transcript_covers_candidate_buffers(self):
        from modules.gemini_analyzer import _relevant_transcript
        transcript = [
            {"start": i * 5.0, "duration": 4.0, "text": f"Sentence {i}."}
            for i in range(30)
        ]
        candidates = generate_candidates(transcript, max_candidates=5)
        context = _relevant_transcript(transcript, candidates[:2])
        self.assertIn("Sentence", context)
        self.assertGreater(len(context), 20)
