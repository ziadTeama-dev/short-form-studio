import unittest

from modules.audio_engine import (
    SilenceWindow,
    build_select_expr,
    kept_duration,
    loudnorm_filter,
    plan_jump_cuts,
    removed_duration,
)


class TestLoudnormFilter(unittest.TestCase):
    def test_default_targets(self):
        expr = loudnorm_filter()
        self.assertIn("loudnorm=", expr)
        self.assertIn("I=-14", expr)
        self.assertIn("TP=-1.5", expr)
        self.assertIn("LRA=11", expr)

    def test_custom_targets(self):
        expr = loudnorm_filter(target_lufs=-16, target_tp=-2, target_lra=7)
        self.assertEqual(expr, "loudnorm=I=-16:TP=-2:LRA=7")


class TestPlanJumpCuts(unittest.TestCase):
    def test_no_silences_keeps_whole_clip(self):
        segments = plan_jump_cuts(30.0, [])
        self.assertEqual(segments, [(0.0, 30.0)])

    def test_short_silence_not_cut(self):
        # A 0.5s pause is normal speech cadence and should be left alone.
        segments = plan_jump_cuts(30.0, [(10.0, 10.5)], min_gap_to_cut=1.2)
        self.assertEqual(segments, [(0.0, 30.0)])

    def test_long_internal_silence_is_cut(self):
        # A 3s dead-air gap in the middle should be removed (with padding).
        segments = plan_jump_cuts(30.0, [(10.0, 13.0)], min_gap_to_cut=1.2, pad=0.1, min_segment=0.35)
        self.assertEqual(len(segments), 2)
        (a1, b1), (a2, b2) = segments
        self.assertAlmostEqual(a1, 0.0)
        self.assertAlmostEqual(b1, 10.1, places=2)
        self.assertAlmostEqual(a2, 12.9, places=2)
        self.assertAlmostEqual(b2, 30.0, places=2)
        # The kept timeline should be shorter than the original by ~the cut.
        self.assertAlmostEqual(kept_duration(segments), 30.0 - (12.9 - 10.1), places=2)

    def test_multiple_cuts_stay_ordered_and_non_overlapping(self):
        segments = plan_jump_cuts(
            60.0,
            [(5.0, 8.0), (20.0, 23.5), (40.0, 41.0)],  # last one below default threshold
            min_gap_to_cut=1.2, pad=0.1,
        )
        # Two long gaps cut, the 1s gap at 40-41 left alone.
        for (a, b) in segments:
            self.assertLessEqual(a, b)
        flat = [t for seg in segments for t in seg]
        self.assertEqual(flat, sorted(flat))

    def test_accepts_silencewindow_objects(self):
        segments = plan_jump_cuts(30.0, [SilenceWindow(10.0, 13.0)], min_gap_to_cut=1.2, pad=0.1)
        self.assertEqual(len(segments), 2)

    def test_protects_leading_and_trailing_silence(self):
        # A long silence right at the very start should not be double-cut
        # here; that's refine_audio_boundaries's job.
        segments = plan_jump_cuts(
            30.0, [(0.0, 2.0), (28.0, 30.0)],
            min_gap_to_cut=1.2, protect_start=0.5, protect_end=0.5,
        )
        self.assertEqual(segments, [(0.0, 30.0)])

    def test_never_returns_empty(self):
        # Pathological: silence covers almost everything with tiny padding
        # eating the remainder — must still return at least one segment.
        segments = plan_jump_cuts(5.0, [(0.6, 4.4)], min_gap_to_cut=1.0, pad=0.1, min_segment=0.35)
        self.assertGreaterEqual(len(segments), 1)
        for a, b in segments:
            self.assertGreaterEqual(b, a)

    def test_zero_duration(self):
        self.assertEqual(plan_jump_cuts(0.0, []), [(0.0, 0.0)])


class TestBuildSelectExpr(unittest.TestCase):
    def test_single_segment(self):
        expr = build_select_expr([(0.0, 10.0)])
        self.assertEqual(expr, "between(t\\,0.000\\,10.000)")

    def test_multiple_segments_joined_with_or(self):
        expr = build_select_expr([(0.0, 5.0), (7.0, 10.0)])
        self.assertEqual(
            expr,
            "between(t\\,0.000\\,5.000)+between(t\\,7.000\\,10.000)",
        )

    def test_empty_segments_falls_back_to_pass_everything(self):
        self.assertEqual(build_select_expr([]), "1")


class TestDurationHelpers(unittest.TestCase):
    def test_kept_and_removed_duration(self):
        segments = [(0.0, 10.0), (12.0, 20.0)]
        self.assertAlmostEqual(kept_duration(segments), 18.0)
        self.assertAlmostEqual(removed_duration(20.0, segments), 2.0)


if __name__ == "__main__":
    unittest.main()
