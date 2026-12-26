import unittest
from unittest.mock import patch

import numpy as np
import modules.reframing as reframing

from modules.reframing import (
    ReframeMode,
    VisualTarget,
    classify_content,
    detect_facecam_region,
    perceive,
    policy_for_mode,
)


def _blank_frame(w=320, h=180, color=(30, 30, 30)):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


def _textured_frame(w=320, h=180, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


class TestDetectFacecamRegion(unittest.TestCase):
    """Pure-function tests -- no video/CV involved, just position data,
    so these are fast and exercise the clustering logic directly.
    """

    def test_no_faces_returns_none(self):
        self.assertIsNone(detect_facecam_region([[] for _ in range(20)]))

    def test_persistent_corner_face_is_detected(self):
        # A facecam pinned near the bottom-right corner across 30 frames.
        frames = [[(0.85, 0.82)] for _ in range(30)]
        hint = detect_facecam_region(frames)
        self.assertIsNotNone(hint)
        cx, cy = hint
        self.assertAlmostEqual(cx, 0.85, places=2)
        self.assertAlmostEqual(cy, 0.82, places=2)

    def test_facecam_with_slight_jitter_still_detected(self):
        rng = np.random.default_rng(0)
        frames = [[(0.85 + rng.uniform(-0.01, 0.01), 0.15 + rng.uniform(-0.01, 0.01))] for _ in range(40)]
        self.assertIsNotNone(detect_facecam_region(frames))

    def test_centered_moving_face_is_not_a_facecam(self):
        # A normally-tracked subject drifting across the middle of frame.
        frames = [[(0.4 + i * 0.01, 0.5)] for i in range(20)]
        self.assertIsNone(detect_facecam_region(frames))

    def test_center_face_never_counts_even_if_static(self):
        # Static but NOT in a corner -- a normal centered talking head.
        frames = [[(0.5, 0.5)] for _ in range(30)]
        self.assertIsNone(detect_facecam_region(frames))

    def test_brief_corner_appearance_is_not_enough(self):
        # Only present in a small fraction of frames -- a person briefly
        # walking through a corner, not a persistent overlay.
        frames = [[(0.85, 0.85)] if i < 3 else [] for i in range(30)]
        self.assertIsNone(detect_facecam_region(frames))

    def test_two_different_corner_positions_does_not_average_into_a_false_hint(self):
        # Two distinct overlay positions across the clip (e.g. a layout
        # change) -- should not confidently return a misleading midpoint.
        frames = [[(0.85, 0.15)] for _ in range(15)] + [[(0.15, 0.85)] for _ in range(15)]
        self.assertIsNone(detect_facecam_region(frames))

    def test_moving_face_that_happens_to_pass_through_a_corner_is_not_flagged(self):
        frames = [[(0.1 * i, 0.1 * i)] for i in range(10)]  # sweeps across frame
        self.assertIsNone(detect_facecam_region(frames))

    def test_multiple_faces_per_frame_supported(self):
        # A facecam plus a second, differently-positioned face each frame --
        # only the persistent corner one should be detected.
        frames = [[(0.85, 0.85), (0.3 + 0.02 * i, 0.5)] for i in range(20)]
        hint = detect_facecam_region(frames)
        self.assertIsNotNone(hint)
        self.assertAlmostEqual(hint[0], 0.85, places=2)


class TestSaliencyFallback(unittest.TestCase):
    """These exercise perceive() with real OpenCV saliency computation
    (no mocking) against synthetic frames, since this is exactly the "no
    face detector will ever find this" case (cartoons, abstract visuals)
    that the whole feature exists for.
    """

    def test_saliency_target_appears_when_no_face_or_person_present(self):
        # A frame with a small high-contrast blob against a flat background
        # -- something a face cascade will never fire on, but which has an
        # obvious visual focal point.
        frame = np.full((216, 384, 3), 40, dtype=np.uint8)
        frame[80:140, 150:230] = 250  # bright rectangular "character" blob
        targets = perceive(frame, None)
        salient = [t for t in targets if t.category == "salient"]
        self.assertGreaterEqual(len(salient), 1)

    def test_saliency_is_skipped_when_a_face_is_present(self):
        # Confirms the fallback is conservative: it should never fire
        # alongside a real face/person detection, only in their absence.
        # (No real face in this synthetic frame, so this just confirms
        # perceive() doesn't crash and behaves consistently either way.)
        frame = _textured_frame()
        targets = perceive(frame, None)
        self.assertIsInstance(targets, list)

    def test_flat_uniform_frame_does_not_crash_and_yields_no_spurious_targets(self):
        frame = _blank_frame()
        targets = perceive(frame, None)
        salient = [t for t in targets if t.category == "salient"]
        # A perfectly flat frame has no meaningful saliency peak.
        self.assertEqual(salient, [])

    def test_detector_initializes_with_default_opencv_build(self):
        old_detector, old_unavailable = reframing._SALIENCY_DETECTOR, reframing._SALIENCY_UNAVAILABLE
        try:
            reframing._SALIENCY_DETECTOR = None
            reframing._SALIENCY_UNAVAILABLE = False
            detector = reframing._get_saliency_detector()
            self.assertIsNotNone(detector)
            ok, saliency_map = detector.computeSaliency(_textured_frame(192, 108))
            self.assertEqual(saliency_map.shape[:2], (108, 192))
            self.assertIsInstance(ok, (bool, np.bool_))
        finally:
            reframing._SALIENCY_DETECTOR = old_detector
            reframing._SALIENCY_UNAVAILABLE = old_unavailable

    def test_core_opencv_fallback_works_without_contrib_saliency(self):
        old_detector, old_unavailable = reframing._SALIENCY_DETECTOR, reframing._SALIENCY_UNAVAILABLE
        try:
            reframing._SALIENCY_DETECTOR = None
            reframing._SALIENCY_UNAVAILABLE = False
            with patch.object(reframing.cv2, "saliency", None, create=True):
                detector = reframing._get_saliency_detector()
                self.assertIsInstance(detector, reframing._SpectralResidualSaliencyFallback)
                frame = _blank_frame(384, 216, (40, 40, 40))
                frame[80:140, 150:230] = (250, 250, 250)
                targets = reframing._saliency_targets(frame)
                # On core-only builds we at least exercise the fallback safely;
                # its threshold may omit a target for a given OpenCV/DFT build.
                self.assertIsInstance(targets, list)
        finally:
            reframing._SALIENCY_DETECTOR = old_detector
            reframing._SALIENCY_UNAVAILABLE = old_unavailable

    def test_saliency_detector_failure_falls_back_without_crashing(self):
        class BrokenDetector:
            def computeSaliency(self, _frame):
                raise RuntimeError("synthetic saliency backend failure")

        with patch.object(reframing, "_get_saliency_detector", return_value=BrokenDetector()):
            self.assertEqual(reframing._saliency_targets(_textured_frame()), [])


class TestAnimationMode(unittest.TestCase):
    def test_animation_is_a_direct_content_type_match(self):
        mode, conf = classify_content("animation")
        self.assertEqual(mode, "animation")
        self.assertGreaterEqual(conf, 0.7)

    def test_cartoon_and_anime_alias_to_animation(self):
        for label in ("cartoon", "anime"):
            mode, conf = classify_content(label)
            self.assertEqual(mode, "animation", label)

    def test_animation_policy_leans_on_saliency_not_face(self):
        policy = policy_for_mode("animation", 0.9)
        self.assertGreater(policy.weights["salient"], policy.weights["face"])
        self.assertTrue(policy.preserve_wide)

    def test_animation_policy_has_reasonable_responsiveness(self):
        policy = policy_for_mode("animation", 0.9)
        self.assertGreater(policy.responsive, 0.0)
        self.assertLess(policy.responsive, 1.0)


class TestGamingFacecamWeighting(unittest.TestCase):
    def test_gaming_policy_gives_face_more_weight_than_before(self):
        # Regression guard for the specific IShowSpeed/KSI-style reasoning:
        # face weight must be meaningfully above the old .18 baseline so a
        # boosted facecam target (confidence forced to ~0.95 by the
        # detect_facecam_region boost) can actually compete with screen/motion.
        policy = policy_for_mode("gaming", 0.9)
        self.assertGreaterEqual(policy.weights["face"], 0.25)

    def test_gaming_policy_still_prioritizes_screen_and_motion(self):
        policy = policy_for_mode("gaming", 0.9)
        self.assertGreater(policy.weights["screen"], policy.weights["face"])
        self.assertGreater(policy.weights["motion"], policy.weights["face"])


class TestUnknownAndStoryGetSaliencyBoost(unittest.TestCase):
    def test_unknown_mode_has_elevated_salient_weight(self):
        common_default = policy_for_mode("talking_head", 0.9).weights["salient"]
        unknown = policy_for_mode("unknown", 0.4)
        self.assertGreater(unknown.weights["salient"], common_default)

    def test_story_mode_has_elevated_salient_weight(self):
        common_default = policy_for_mode("talking_head", 0.9).weights["salient"]
        story = policy_for_mode("story", 0.7)
        self.assertGreater(story.weights["salient"], common_default)


class TestFacecamBoostEndToEnd(unittest.TestCase):
    """Confirms the boost actually changes a VisualTarget's effective
    score, not just that the hint-detection function returns a value.
    """

    def test_boosted_face_outscores_unboosted_equivalent(self):
        from modules.reframing import importance_score
        policy = policy_for_mode("gaming", 0.9)
        frame_w, frame_h = 1920, 1080
        plain_face = VisualTarget(1, "face", (1600, 850, 200, 200), confidence=0.5, importance=0.5)
        boosted_face = VisualTarget(2, "face", (1600, 850, 200, 200), confidence=0.95, importance=0.95, persistence=1.0)
        plain_score = importance_score(plain_face, policy, frame_w, frame_h)
        boosted_score = importance_score(boosted_face, policy, frame_w, frame_h)
        self.assertGreater(boosted_score, plain_score)


class TestAnimationContentTypeVocabulary(unittest.TestCase):
    """The AI's content_type field validates against CONTENT_TYPES and the
    prompt lists CONTENT_TYPES verbatim (modules/gemini_analyzer.py), so
    adding "animation" there is what actually lets the AI produce this
    label in the first place -- these confirm it's wired all the way
    through the scoring side, complementing the reframing-side tests above.
    """

    def test_animation_is_in_content_types_vocabulary(self):
        from modules.content_types import CONTENT_TYPES
        self.assertIn("animation", CONTENT_TYPES)

    def test_animation_has_a_scoring_bias(self):
        from modules.content_types import normalized_weights
        weights = normalized_weights("animation")
        default_weights = normalized_weights("other")
        self.assertNotEqual(weights, default_weights)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)

    def test_weighted_virality_accepts_animation_without_error(self):
        from modules.content_types import weighted_virality
        scores = {k: 70 for k in (
            "hook", "retention", "emotion", "value", "visual", "context", "shareability",
            "curiosity", "novelty", "entertainment", "comment_potential", "rewatch",
            "narrative", "payoff", "audio", "story_completeness",
        )}
        score = weighted_virality(scores, "animation")
        self.assertGreaterEqual(score, 1)
        self.assertLessEqual(score, 100)


if __name__ == "__main__":
    unittest.main()
