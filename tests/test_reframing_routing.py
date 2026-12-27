import unittest
from unittest.mock import patch

from modules.reframing import ReframingPolicy, apply_strategy_responsiveness, classify_content
from modules.video_processor import should_route_to_editorial


class TestClassifyContentAliases(unittest.TestCase):
    """The AI's content_type vocabulary (modules.content_types.CONTENT_TYPES)
    is broader than reframing.ReframeMode; these confirm the alias table
    maps the common labels to a mode with high confidence instead of
    silently falling through to the low-confidence "unknown" heuristic.
    """

    def test_two_person_labels(self):
        for label in ("interview", "street_interview"):
            mode, conf = classify_content(label)
            self.assertEqual(mode, "two_person", label)
            self.assertGreaterEqual(conf, 0.7)

    def test_talking_head_labels(self):
        for label in ("podcast", "business", "entrepreneurship", "news", "motivation"):
            mode, conf = classify_content(label)
            self.assertEqual(mode, "talking_head", label)
            self.assertGreaterEqual(conf, 0.7)

    def test_group_label(self):
        mode, conf = classify_content("multi_speaker")
        self.assertEqual(mode, "group")
        self.assertGreaterEqual(conf, 0.7)

    def test_story_labels(self):
        for label in ("movies_commentary", "documentary", "storytelling", "drama"):
            mode, conf = classify_content(label)
            self.assertEqual(mode, "story", label)

    def test_presentation_labels(self):
        for label in ("lecture", "speech"):
            mode, conf = classify_content(label)
            self.assertEqual(mode, "presentation", label)

    def test_direct_mode_matches(self):
        for label in ("reaction", "gaming", "sports", "tutorial"):
            mode, conf = classify_content(label)
            self.assertEqual(mode, label)
            self.assertGreaterEqual(conf, 0.7)

    def test_ambiguous_labels_fall_through_to_heuristic_not_a_guess(self):
        # These genuinely vary in composition; asserting a fixed mode would
        # just be a different guess. What matters is they DON'T get a
        # high-confidence alias match with no supporting frame data.
        for label in ("comedy", "finance", "lifestyle", "debate", "education"):
            mode, conf = classify_content(label)
            self.assertLess(conf, 0.7, f"{label} should not high-confidence-alias without frame data")

    def test_unrecognized_label_is_low_confidence(self):
        mode, conf = classify_content("totally_unknown_label_xyz")
        self.assertEqual(mode, "unknown")
        self.assertLess(conf, 0.5)


class TestApplyStrategyResponsiveness(unittest.TestCase):
    def _policy(self, responsive=0.30):
        return ReframingPolicy(
            mode="talking_head", confidence=0.9, weights={},
            preferred_scale=1.05, max_scale=1.10, responsive=responsive, preserve_wide=False,
        )

    def test_dynamic_face_increases_responsiveness(self):
        base = self._policy(0.30)
        out = apply_strategy_responsiveness(base, "dynamic_face")
        self.assertGreater(out.responsive, base.responsive)

    def test_smooth_face_decreases_responsiveness(self):
        base = self._policy(0.30)
        out = apply_strategy_responsiveness(base, "smooth_face")
        self.assertLess(out.responsive, base.responsive)

    def test_hybrid_is_close_to_baseline(self):
        base = self._policy(0.30)
        out = apply_strategy_responsiveness(base, "hybrid")
        self.assertAlmostEqual(out.responsive, base.responsive * 1.05, places=4)

    def test_auto_and_center_leave_policy_untouched(self):
        base = self._policy(0.30)
        self.assertEqual(apply_strategy_responsiveness(base, "auto"), base)
        self.assertEqual(apply_strategy_responsiveness(base, "center"), base)
        self.assertEqual(apply_strategy_responsiveness(base, None), base)

    def test_result_is_clamped(self):
        # A very high baseline pushed further by dynamic_face must still clamp.
        base = self._policy(0.80)
        out = apply_strategy_responsiveness(base, "dynamic_face")
        self.assertLessEqual(out.responsive, 0.90)

    def test_other_policy_fields_are_preserved(self):
        base = self._policy(0.30)
        out = apply_strategy_responsiveness(base, "dynamic_face")
        self.assertEqual(out.preferred_scale, base.preferred_scale)
        self.assertEqual(out.max_scale, base.max_scale)
        self.assertEqual(out.preserve_wide, base.preserve_wide)


class TestShouldRouteToEditorial(unittest.TestCase):
    def test_interview_routes_to_editorial(self):
        self.assertTrue(should_route_to_editorial("interview", "smooth_face"))

    def test_podcast_routes_to_editorial(self):
        self.assertTrue(should_route_to_editorial("podcast", "smooth_face"))

    def test_multi_speaker_routes_to_editorial(self):
        self.assertTrue(should_route_to_editorial("multi_speaker", "hybrid"))

    def test_reaction_routes_to_editorial(self):
        self.assertTrue(should_route_to_editorial("reaction", "dynamic_face"))

    def test_gaming_does_not_route_to_editorial(self):
        self.assertFalse(should_route_to_editorial("gaming", "smooth_face"))

    def test_sports_does_not_route_to_editorial(self):
        self.assertFalse(should_route_to_editorial("sports", "dynamic_face"))

    def test_screen_recording_style_content_does_not_route_to_editorial(self):
        self.assertFalse(should_route_to_editorial("technology", "smooth_face"))  # aliases to "tutorial"

    def test_ambiguous_content_type_does_not_route_to_editorial(self):
        # "comedy" has no confident alias -- must not guess its way into the
        # editorial engine, since it might not even have a face on screen.
        self.assertFalse(should_route_to_editorial("comedy", "smooth_face"))

    def test_no_content_type_with_explicit_manual_strategy_uses_legacy_editorial_fallback(self):
        self.assertTrue(should_route_to_editorial(None, "dynamic_face"))
        self.assertTrue(should_route_to_editorial("", "hybrid"))

    def test_no_content_type_with_auto_strategy_does_not_route_to_editorial(self):
        self.assertFalse(should_route_to_editorial(None, "auto"))

    def test_center_strategy_with_face_centric_content_still_routes(self):
        # Both engines resolve "center" identically (a plain centered crop),
        # so routing doesn't need to special-case it.
        self.assertTrue(should_route_to_editorial("interview", "center"))


class TestRoutingIsWiredIntoProcessClip(unittest.TestCase):
    """Confirms should_route_to_editorial's decision actually determines
    which engine process_clip calls, using mocks so this doesn't need a
    real video file — the real-video render path is covered separately in
    tests/test_video_processor_v28.py.
    """

    def test_interview_content_calls_editorial_engine_not_content_aware(self):
        import modules.video_processor as vp
        with patch.object(vp, "find_ffmpeg", return_value="/usr/bin/ffmpeg"), \
             patch.object(vp, "probe_media", return_value={"width": 1920, "height": 1080, "has_audio": True, "duration": 20.0}), \
             patch.object(vp, "refine_audio_boundaries", return_value=(0.0, 15.0, {})), \
             patch.object(vp, "estimate_editorial_focus_track", return_value=([], 0.5, 1)) as editorial_mock, \
             patch.object(vp, "estimate_content_aware_camera_track") as content_aware_mock, \
             patch.object(vp, "_video_filter", return_value="crop=1:1:0:0"), \
             patch.object(vp, "run_command") as run_command_mock, \
             patch.object(vp, "validate_media_file", return_value={"duration": 15.0, "width": 1080, "height": 1920, "has_audio": True}):
            run_command_mock.return_value.returncode = 0
            vp.process_clip(
                "in.mp4", "out.mp4", 0.0, 15.0, transcript=None, add_captions=False,
                platform="tiktok", reframing_strategy="smooth_face", content_type="interview",
            )
        editorial_mock.assert_called_once()
        content_aware_mock.assert_not_called()

    def test_gaming_content_calls_content_aware_engine_not_editorial(self):
        import modules.video_processor as vp
        with patch.object(vp, "find_ffmpeg", return_value="/usr/bin/ffmpeg"), \
             patch.object(vp, "probe_media", return_value={"width": 1920, "height": 1080, "has_audio": True, "duration": 20.0}), \
             patch.object(vp, "refine_audio_boundaries", return_value=(0.0, 15.0, {})), \
             patch.object(vp, "estimate_editorial_focus_track") as editorial_mock, \
             patch.object(vp, "estimate_content_aware_camera_track", return_value=([], (0.5, 0.5, 1.0), "gaming", 0.9, 1)) as content_aware_mock, \
             patch.object(vp, "_video_filter", return_value="crop=1:1:0:0"), \
             patch.object(vp, "run_command") as run_command_mock, \
             patch.object(vp, "validate_media_file", return_value={"duration": 15.0, "width": 1080, "height": 1920, "has_audio": True}):
            run_command_mock.return_value.returncode = 0
            vp.process_clip(
                "in.mp4", "out.mp4", 0.0, 15.0, transcript=None, add_captions=False,
                platform="tiktok", reframing_strategy="smooth_face", content_type="gaming",
            )
        content_aware_mock.assert_called_once()
        editorial_mock.assert_not_called()


    def test_auto_process_clip_invokes_per_shot_planner_with_gemini_hint(self):
        import modules.video_processor as vp
        from types import SimpleNamespace
        metadata = {"width": 1920, "height": 1080, "has_audio": True, "duration": 20.0}
        with patch.object(vp, "find_ffmpeg", return_value="/usr/bin/ffmpeg"), \
             patch.object(vp, "validate_media_file", return_value=metadata), \
             patch.object(vp, "refine_audio_boundaries", return_value=(0.0, 15.0, {})), \
             patch.object(vp, "detect_letterbox_bars", return_value=None), \
             patch.object(vp, "ENABLE_FRAMING_DECISION", True), \
             patch.object(vp, "plan_framing_per_shot", return_value=(None, {"reframing_hint": "dynamic_face"})) as planner_mock, \
             patch.object(vp, "estimate_content_aware_camera_track", return_value=([], (0.5, 0.5, 1.0), "gaming", 0.9, 1)), \
             patch.object(vp, "_video_filter", return_value="null"), \
             patch.object(vp, "run_command", return_value=SimpleNamespace(returncode=0, stderr="", stdout="")):
            result = vp.process_clip(
                "in.mp4", "out.mp4", 0.0, 15.0, transcript=None, add_captions=False,
                platform="tiktok", reframing_strategy="auto", reframing_hint="dynamic_face",
                content_type="gaming", normalize_loudness=False, return_details=True,
            )
        planner_mock.assert_called_once()
        self.assertEqual(planner_mock.call_args.kwargs["reframing_hint"], "dynamic_face")
        self.assertIsNotNone(result.edit_timeline)
        self.assertEqual(result.edit_timeline.output_duration, 15.0)


if __name__ == "__main__":
    unittest.main()
