"""Tests for the framing decision layer.

Covers the 15 scenarios required by the framing spec. Every test builds
normalized target geometry directly rather than rendering video, because the
decision layer is deliberately pure -- that's what makes these fast enough to
run on every change and precise enough to assert on the actual decision
rather than on pixels.

Aspect ratio note: 16/9 ≈ 1.778 source, 9/16 = 0.5625 target. The widest a
full-height vertical crop can keep is 0.5625/1.778 ≈ 0.316 of source width.
Several tests hinge on that number.
"""
import unittest

from modules.framing import (
    FramingAction,
    TargetTracker,
    TrackedTarget,
    TrackState,
    crop_necessity,
    decide_framing,
    enclosing_region,
    group_subjects,
    max_crop_width,
    select_best_candidate,
    validate_camera_path,
    validate_framing,
)
from modules.framing.candidates import crop_rect

WIDE = 16 / 9
VERTICAL = 9 / 16
SQUARE = 1.0


def target(tid, category, x, y, w, h, importance=0.8, confidence=0.8, velocity=(0.0, 0.0), hits=6, age=6):
    t = TrackedTarget(
        track_id=tid, category=category, bbox=(x, y, w, h),
        confidence=confidence, importance=importance, velocity=velocity,
        hits=hits, age=age, state=TrackState.CONFIRMED.value,
    )
    return t


def face(tid, cx, cy, size=0.10, **kw):
    """A face centred at (cx, cy)."""
    return target(tid, "face", cx - size / 2, cy - size / 2, size, size * WIDE * 0.55, **kw)


# --------------------------------------------------------------------------
# Scenario 1: single-person talking head -> cropping is appropriate
# --------------------------------------------------------------------------
class TestSingleTalkingHead(unittest.TestCase):
    def test_crop_is_recommended(self):
        targets = [face(1, 0.5, 0.42, size=0.13)]
        decision = decide_framing(targets, WIDE)
        self.assertTrue(decision.crop_required)
        self.assertIn(decision.action, {
            FramingAction.STATIC_REFRAME.value, FramingAction.DYNAMIC_REFRAME.value,
        })

    def test_crop_necessity_is_high(self):
        targets = [face(1, 0.5, 0.42, size=0.13)]
        score, reason, _ = crop_necessity(targets, WIDE)
        self.assertGreater(score, 0.5, reason)

    def test_static_reframe_when_subject_is_still(self):
        targets = [face(1, 0.5, 0.42, size=0.13, velocity=(0.0, 0.0))]
        decision = decide_framing(targets, WIDE)
        self.assertEqual(decision.action, FramingAction.STATIC_REFRAME.value)
        self.assertFalse(decision.tracking_required)


# --------------------------------------------------------------------------
# Scenario 2: two-person interview
# --------------------------------------------------------------------------
class TestTwoPersonInterview(unittest.TestCase):
    def test_close_pair_is_one_group(self):
        targets = [face(1, 0.42, 0.45), face(2, 0.58, 0.45)]
        groups = group_subjects(targets)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)

    def test_close_pair_can_still_be_cropped(self):
        targets = [face(1, 0.44, 0.45, size=0.08), face(2, 0.56, 0.45, size=0.08)]
        decision = decide_framing(targets, WIDE)
        self.assertTrue(decision.crop_required)

    def test_far_apart_speakers_are_separate_groups(self):
        targets = [face(1, 0.15, 0.45), face(2, 0.85, 0.45)]
        groups = group_subjects(targets)
        self.assertEqual(len(groups), 2)

    def test_far_apart_speakers_do_not_get_an_aggressive_crop(self):
        """The case the old engine mishandled: averaging to the empty middle."""
        targets = [face(1, 0.15, 0.45), face(2, 0.85, 0.45)]
        decision = decide_framing(targets, WIDE)
        self.assertLess(decision.crop_necessity, 0.5)
        self.assertEqual(decision.action, FramingAction.PAD.value)

    def test_far_apart_pair_wins_pad_over_crop_candidates(self):
        targets = [face(1, 0.15, 0.45), face(2, 0.85, 0.45)]
        decision = decide_framing(targets, WIDE)
        winner, _all = select_best_candidate(targets, decision, WIDE)
        self.assertTrue(winner.is_pad, f"expected pad, got {winner.name}")


# --------------------------------------------------------------------------
# Scenario 3 & 13: moving subject / rapid movement
# --------------------------------------------------------------------------
class TestMovingSubject(unittest.TestCase):
    def test_moving_subject_requires_tracking(self):
        targets = [face(1, 0.5, 0.45, velocity=(0.05, 0.0))]
        decision = decide_framing(targets, WIDE)
        self.assertTrue(decision.tracking_required)
        self.assertEqual(decision.action, FramingAction.DYNAMIC_REFRAME.value)

    def test_still_subject_does_not_require_tracking(self):
        targets = [face(1, 0.5, 0.45, velocity=(0.001, 0.0))]
        decision = decide_framing(targets, WIDE)
        self.assertFalse(decision.tracking_required)

    def test_rapid_movement_still_produces_a_valid_decision(self):
        targets = [face(1, 0.5, 0.45, velocity=(0.30, 0.10))]
        decision = decide_framing(targets, WIDE)
        self.assertTrue(decision.tracking_required)
        self.assertGreater(decision.confidence, 0.0)


# --------------------------------------------------------------------------
# Scenario 4 & 15: multiple people crossing / identity switching
# --------------------------------------------------------------------------
class TestTrackingIdentity(unittest.TestCase):
    def test_ids_are_stable_for_two_separated_people(self):
        tracker = TargetTracker()
        for i in range(5):
            tracker.update([
                {"category": "face", "bbox": (0.20 + i * 0.01, 0.4, 0.1, 0.15), "confidence": 0.9},
                {"category": "face", "bbox": (0.70 - i * 0.01, 0.4, 0.1, 0.15), "confidence": 0.9},
            ])
        tracks = [t for t in tracker.tracks if t.state != TrackState.LOST.value]
        self.assertEqual(len(tracks), 2)
        self.assertEqual({t.track_id for t in tracks}, {1, 2})

    def test_crossing_subjects_do_not_swap_identity(self):
        """Two faces converge then separate; each keeps its original ID."""
        tracker = TargetTracker()
        left_id = right_id = None
        for step in range(9):
            lx = 0.20 + step * 0.05          # moving right
            rx = 0.70 - step * 0.05          # moving left
            visible = tracker.update([
                {"category": "face", "bbox": (lx, 0.4, 0.09, 0.14), "confidence": 0.9},
                {"category": "face", "bbox": (rx, 0.4, 0.09, 0.14), "confidence": 0.9},
            ])
            if step == 0:
                by_x = sorted(visible, key=lambda t: t.center[0])
                left_id, right_id = by_x[0].track_id, by_x[1].track_id

        final = {t.track_id: t for t in tracker.tracks if t.state != TrackState.LOST.value}
        self.assertIn(left_id, final)
        self.assertIn(right_id, final)
        # The originally-left track should have ended up on the right.
        self.assertGreater(final[left_id].center[0], final[right_id].center[0])

    def test_velocity_is_estimated(self):
        tracker = TargetTracker()
        for i in range(5):
            tracker.update([{"category": "face", "bbox": (0.2 + i * 0.05, 0.4, 0.1, 0.15), "confidence": 0.9}])
        track = tracker.tracks[0]
        self.assertGreater(track.velocity[0], 0.005)


# --------------------------------------------------------------------------
# Scenario 14: target temporarily leaving frame
# --------------------------------------------------------------------------
class TestTargetLeavingFrame(unittest.TestCase):
    def test_brief_miss_does_not_destroy_the_track(self):
        tracker = TargetTracker(max_misses=3)
        for i in range(4):
            tracker.update([{"category": "face", "bbox": (0.3 + i * 0.02, 0.4, 0.1, 0.15), "confidence": 0.9}])
        original_id = tracker.tracks[0].track_id
        tracker.update([])   # one missed frame
        still_there = [t for t in tracker.tracks if t.track_id == original_id]
        self.assertEqual(len(still_there), 1)
        self.assertNotEqual(still_there[0].state, TrackState.LOST.value)

    def test_reacquired_target_keeps_its_id(self):
        tracker = TargetTracker(max_misses=3)
        for i in range(4):
            tracker.update([{"category": "face", "bbox": (0.30 + i * 0.02, 0.4, 0.1, 0.15), "confidence": 0.9}])
        original_id = tracker.tracks[0].track_id
        tracker.update([])
        visible = tracker.update([{"category": "face", "bbox": (0.40, 0.4, 0.1, 0.15), "confidence": 0.9}])
        self.assertEqual([t.track_id for t in visible], [original_id])

    def test_long_absence_eventually_marks_track_lost(self):
        tracker = TargetTracker(max_misses=2)
        tracker.update([{"category": "face", "bbox": (0.3, 0.4, 0.1, 0.15), "confidence": 0.9}])
        for _ in range(4):
            tracker.update([])
        self.assertTrue(all(
            t.state == TrackState.LOST.value for t in tracker.tracks
        ) or not tracker.tracks)

    def test_shot_boundary_reset_clears_identities(self):
        tracker = TargetTracker()
        tracker.update([{"category": "face", "bbox": (0.3, 0.4, 0.1, 0.15), "confidence": 0.9}])
        tracker.reset()
        self.assertEqual(tracker.tracks, [])

    def test_persistence_reflects_real_history(self):
        tracker = TargetTracker()
        for i in range(8):
            tracker.update([{"category": "face", "bbox": (0.3, 0.4, 0.1, 0.15), "confidence": 0.9}])
        steady = tracker.tracks[0].persistence

        flaky_tracker = TargetTracker()
        flaky_tracker.update([{"category": "face", "bbox": (0.3, 0.4, 0.1, 0.15), "confidence": 0.9}])
        flaky = flaky_tracker.tracks[0].persistence
        self.assertGreater(steady, flaky)


# --------------------------------------------------------------------------
# Scenario 5 & 6: gameplay / screen recording -> preserve the information
# --------------------------------------------------------------------------
class TestGameplayAndScreen(unittest.TestCase):
    def test_wide_screen_region_lowers_crop_necessity(self):
        targets = [target(1, "screen", 0.05, 0.10, 0.90, 0.75, importance=0.8)]
        score, reason, evidence = crop_necessity(targets, WIDE)
        self.assertGreaterEqual(evidence["wide_preserve_regions"], 1)
        self.assertLess(score, 0.45, reason)

    def test_gameplay_with_hud_prefers_padding_over_destructive_crop(self):
        targets = [
            target(1, "screen", 0.02, 0.05, 0.96, 0.85, importance=0.85),
            target(2, "text", 0.03, 0.80, 0.25, 0.10, importance=0.6),
        ]
        decision = decide_framing(targets, WIDE)
        self.assertFalse(decision.crop_required)
        self.assertEqual(decision.action, FramingAction.PAD.value)

    def test_facecam_plus_gameplay_keeps_both_considered(self):
        targets = [
            target(1, "screen", 0.02, 0.05, 0.96, 0.85, importance=0.8),
            face(2, 0.86, 0.80, size=0.09),
        ]
        decision = decide_framing(targets, WIDE)
        self.assertTrue(decision.preserve_text or decision.action == FramingAction.PAD.value)


# --------------------------------------------------------------------------
# Scenario 7 & 8: subtitle-heavy video / important edge content
# --------------------------------------------------------------------------
class TestPreserveRegions(unittest.TestCase):
    def test_edge_anchored_text_lowers_crop_necessity(self):
        centered = [face(1, 0.5, 0.45, size=0.12)]
        with_edge_text = centered + [
            target(2, "text", 0.02, 0.60, 0.14, 0.08, importance=0.7),
            target(3, "text", 0.86, 0.60, 0.12, 0.08, importance=0.7),
        ]
        base, _, _ = crop_necessity(centered, WIDE)
        reduced, _, evidence = crop_necessity(with_edge_text, WIDE)
        self.assertEqual(evidence["endangered_preserve_regions"], 2)
        self.assertLess(reduced, base)

    def test_validation_flags_a_cropped_preserve_region(self):
        targets = [target(1, "text", 0.02, 0.5, 0.15, 0.08, importance=0.7)]
        crop = crop_rect(0.7, 0.5, 1.0, WIDE)
        report = validate_framing(targets, crop)
        self.assertIn("preserve_region_cropped", report.codes())

    def test_low_importance_text_does_not_veto(self):
        targets = [target(1, "text", 0.02, 0.5, 0.15, 0.08, importance=0.1)]
        crop = crop_rect(0.7, 0.5, 1.0, WIDE)
        report = validate_framing(targets, crop)
        self.assertNotIn("preserve_region_cropped", report.codes())


# --------------------------------------------------------------------------
# Scenario 9: already-vertical content -> preserve, don't reprocess
# --------------------------------------------------------------------------
class TestAlreadyVertical(unittest.TestCase):
    def test_vertical_source_is_preserved(self):
        targets = [face(1, 0.5, 0.4, size=0.2)]
        decision = decide_framing(targets, VERTICAL)
        self.assertEqual(decision.action, FramingAction.PRESERVE_ORIGINAL.value)
        self.assertFalse(decision.crop_required)
        self.assertFalse(decision.tracking_required)

    def test_vertical_source_has_zero_crop_necessity(self):
        score, reason, evidence = crop_necessity([face(1, 0.5, 0.4)], VERTICAL)
        self.assertEqual(score, 0.0)
        self.assertTrue(evidence["already_vertical"])

    def test_near_vertical_source_is_also_preserved(self):
        decision = decide_framing([face(1, 0.5, 0.4)], VERTICAL * 1.05)
        self.assertEqual(decision.action, FramingAction.PRESERVE_ORIGINAL.value)

    def test_square_source_is_not_treated_as_vertical(self):
        _score, _reason, evidence = crop_necessity([face(1, 0.5, 0.4)], SQUARE)
        self.assertFalse(evidence["already_vertical"])


# --------------------------------------------------------------------------
# Scenario 10 & 12: wide cinematic / cropping should NOT happen
# --------------------------------------------------------------------------
class TestCroppingShouldNotHappen(unittest.TestCase):
    def test_information_on_both_edges_prevents_cropping(self):
        targets = [
            face(1, 0.10, 0.45, size=0.08),
            face(2, 0.90, 0.45, size=0.08),
            target(3, "text", 0.02, 0.85, 0.20, 0.08, importance=0.6),
        ]
        decision = decide_framing(targets, WIDE)
        self.assertFalse(decision.crop_required)

    def test_cinematic_wide_with_no_subject_avoids_aggressive_crop(self):
        targets = [target(1, "salient", 0.30, 0.35, 0.40, 0.30, importance=0.4)]
        score, reason, _ = crop_necessity(targets, WIDE)
        self.assertLess(score, 0.5, reason)

    def test_pad_is_chosen_when_padding_allowed(self):
        targets = [face(1, 0.08, 0.45, size=0.07), face(2, 0.92, 0.45, size=0.07)]
        decision = decide_framing(targets, WIDE, allow_padding=True)
        self.assertEqual(decision.action, FramingAction.PAD.value)

    def test_falls_back_to_static_crop_when_padding_unavailable(self):
        targets = [face(1, 0.08, 0.45, size=0.07), face(2, 0.92, 0.45, size=0.07)]
        decision = decide_framing(targets, WIDE, allow_padding=False)
        self.assertEqual(decision.action, FramingAction.STATIC_REFRAME.value)
        self.assertTrue(decision.crop_required)


# --------------------------------------------------------------------------
# Scenario 11: no-face / no-person scene
# --------------------------------------------------------------------------
class TestNoSubjectScene(unittest.TestCase):
    def test_no_targets_at_all_still_returns_a_decision(self):
        decision = decide_framing([], WIDE)
        self.assertIsNotNone(decision.action)
        self.assertGreaterEqual(decision.confidence, 0.0)

    def test_no_subject_lowers_crop_necessity(self):
        with_subject, _, _ = crop_necessity([face(1, 0.5, 0.45, size=0.12)], WIDE)
        without, _, _ = crop_necessity([target(1, "motion", 0.4, 0.4, 0.2, 0.2, importance=0.4)], WIDE)
        self.assertLess(without, with_subject)

    def test_composition_is_neutral_without_subjects(self):
        from modules.framing.composition import composition_score
        crop = crop_rect(0.5, 0.5, 1.0, WIDE)
        self.assertAlmostEqual(composition_score([], crop), 0.5, places=6)


# --------------------------------------------------------------------------
# max_crop_width: the geometric constraint the old engine couldn't express
# --------------------------------------------------------------------------
class TestMaxCropWidth(unittest.TestCase):
    def test_16_9_source_max_width(self):
        self.assertAlmostEqual(max_crop_width(WIDE), 0.3164, places=3)

    def test_vertical_source_can_keep_everything(self):
        self.assertEqual(max_crop_width(VERTICAL), 1.0)

    def test_square_source(self):
        self.assertAlmostEqual(max_crop_width(SQUARE), 0.5625, places=4)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
class TestValidation(unittest.TestCase):
    def test_face_cut_in_half_is_critical(self):
        f = face(1, 0.30, 0.45, size=0.12)   # face spans x 0.24 -> 0.36
        # Crop starting at x=0.30 slices the face exactly in half.
        crop = crop_rect(0.458, 0.45, 1.0, WIDE)
        report = validate_framing([f], crop)
        self.assertIn("subject_clipped", report.codes())
        self.assertFalse(report.is_acceptable)

    def test_fully_visible_face_has_no_issues(self):
        f = face(1, 0.5, 0.45, size=0.10)
        crop = crop_rect(0.5, 0.45, 1.0, WIDE)
        report = validate_framing([f], crop)
        self.assertEqual(report.codes(), [])
        self.assertTrue(report.is_acceptable)

    def test_excessive_zoom_is_flagged(self):
        f = face(1, 0.5, 0.45, size=0.10)
        crop = crop_rect(0.5, 0.45, 1.5, WIDE)
        report = validate_framing([f], crop, max_zoom=1.18, scale=1.5)
        self.assertIn("excessive_zoom", report.codes())

    def test_camera_jump_is_detected(self):
        path = [(0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 0.5, 1.0), (1.0, 0.9, 0.5, 1.0)]
        report = validate_camera_path(path)
        self.assertIn("camera_jump", report.codes())

    def test_smooth_path_has_no_issues(self):
        path = [(i * 0.5, 0.5 + i * 0.01, 0.5, 1.0) for i in range(6)]
        report = validate_camera_path(path)
        self.assertNotIn("camera_jump", report.codes())

    def test_nervous_jitter_is_detected(self):
        path = [(i * 0.5, 0.5 + (0.0005 if i % 2 else 0.0), 0.5, 1.0) for i in range(12)]
        report = validate_camera_path(path)
        self.assertIn("camera_jitter", report.codes())

    def test_static_path_is_perfectly_stable(self):
        path = [(i * 0.5, 0.5, 0.5, 1.0) for i in range(6)]
        report = validate_camera_path(path)
        self.assertEqual(report.codes(), [])
        self.assertAlmostEqual(report.stability, 1.0, places=6)


# --------------------------------------------------------------------------
# Candidate selection
# --------------------------------------------------------------------------
class TestCandidateSelection(unittest.TestCase):
    def test_multiple_distinct_candidates_are_generated(self):
        targets = [face(1, 0.5, 0.45, size=0.12)]
        decision = decide_framing(targets, WIDE)
        _winner, all_candidates = select_best_candidate(targets, decision, WIDE)
        self.assertGreaterEqual(len(all_candidates), 2)
        self.assertEqual(len({c.name for c in all_candidates}), len(all_candidates))

    def test_every_candidate_is_scored(self):
        targets = [face(1, 0.5, 0.45, size=0.12)]
        decision = decide_framing(targets, WIDE)
        _winner, all_candidates = select_best_candidate(targets, decision, WIDE)
        for c in all_candidates:
            self.assertGreaterEqual(c.score, 0.0)
            self.assertLessEqual(c.score, 1.0)

    def test_winner_is_the_highest_scoring_acceptable_candidate(self):
        targets = [face(1, 0.5, 0.45, size=0.12)]
        decision = decide_framing(targets, WIDE)
        winner, all_candidates = select_best_candidate(targets, decision, WIDE)
        acceptable = [c for c in all_candidates if c.report is None or c.report.is_acceptable]
        self.assertEqual(winner.score, max(c.score for c in acceptable))

    def test_centred_subject_prefers_a_crop_over_padding(self):
        targets = [face(1, 0.5, 0.45, size=0.14)]
        decision = decide_framing(targets, WIDE)
        winner, _ = select_best_candidate(targets, decision, WIDE)
        self.assertFalse(winner.is_pad)

    def test_holding_previous_framing_is_preferred_over_a_tiny_drift(self):
        targets = [face(1, 0.52, 0.45, size=0.12)]
        decision = decide_framing(targets, WIDE)
        winner, _ = select_best_candidate(targets, decision, WIDE, previous=(0.50, 0.45, 1.0))
        self.assertLess(abs(winner.center_x - 0.50), 0.06)

    def test_candidate_crops_stay_inside_the_frame(self):
        targets = [face(1, 0.95, 0.45, size=0.10)]
        decision = decide_framing(targets, WIDE)
        _winner, all_candidates = select_best_candidate(targets, decision, WIDE)
        for c in all_candidates:
            x, y, w, h = c.crop
            self.assertGreaterEqual(x, -1e-6)
            self.assertGreaterEqual(y, -1e-6)
            self.assertLessEqual(x + w, 1.0 + 1e-6)
            self.assertLessEqual(y + h, 1.0 + 1e-6)


class TestGroupingAndRegions(unittest.TestCase):
    def test_enclosing_region_covers_all_targets(self):
        targets = [face(1, 0.3, 0.4, size=0.1), face(2, 0.6, 0.5, size=0.1)]
        region = enclosing_region(targets, margin=0.0)
        for t in targets:
            self.assertGreaterEqual(t.bbox[0], region.x - 1e-6)
            self.assertLessEqual(t.bbox[0] + t.bbox[2], region.x + region.w + 1e-6)

    def test_enclosing_region_of_empty_list_is_none(self):
        self.assertIsNone(enclosing_region([]))

    def test_grouping_ignores_low_importance_targets(self):
        targets = [face(1, 0.3, 0.4), face(2, 0.9, 0.4, importance=0.05)]
        groups = group_subjects(targets)
        self.assertEqual(sum(len(g) for g in groups), 1)

    def test_three_person_row_is_one_group(self):
        targets = [face(1, 0.35, 0.45, size=0.08), face(2, 0.50, 0.45, size=0.08), face(3, 0.65, 0.45, size=0.08)]
        groups = group_subjects(targets)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 3)


if __name__ == "__main__":
    unittest.main()
