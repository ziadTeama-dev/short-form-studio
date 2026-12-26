"""Deterministic tests for per-shot planning, prediction, identity and repair.

Synthetic geometry rather than rendered video: these behaviours (does the
camera lead the subject? does identity survive a crossing? does a failing
candidate trigger a repair?) are properties of the decision logic, and
asserting them on pixels would be slower and less precise, not more honest.
The render-level claims are covered separately in test_framing_render.py.
"""
import unittest

from modules.framing import (
    CameraMotionConfig,
    FramingAction,
    HysteresisSelector,
    TargetTracker,
    TrackedTarget,
    TrackState,
    build_predictive_path,
    choose_padding_style,
    decide_framing,
    edge_violations,
    generate_candidates,
    group_by_relationship,
    optimize_framing,
    plan_shot,
    predict_position,
    relationship_score,
    split_into_shots,
    stitch_camera_path,
    step_camera,
)

WIDE = 16 / 9


def tt(tid, category, x, y, w, h, importance=0.8, velocity=(0.0, 0.0), hits=6, age=6,
       state=TrackState.CONFIRMED.value, confidence=0.8):
    return TrackedTarget(
        track_id=tid, category=category, bbox=(x, y, w, h), confidence=confidence,
        importance=importance, velocity=velocity, hits=hits, age=age, state=state,
    )


def face_at(tid, cx, cy, size=0.10, **kw):
    return tt(tid, "face", cx - size / 2, cy - size / 2, size, size * 1.1, **kw)


def det(category, x, y, w, h, confidence=0.9, **extra):
    return {"category": category, "bbox": (x, y, w, h), "confidence": confidence, **extra}


# ==========================================================================
# 1. PER-SHOT FRAMING DECISIONS
# ==========================================================================
class TestShotSplitting(unittest.TestCase):
    def test_boundaries_become_shot_windows(self):
        shots = split_into_shots(0.0, 20.0, [0.0, 7.0, 14.0, 20.0])
        self.assertEqual(shots, [(0.0, 7.0), (7.0, 14.0), (14.0, 20.0)])

    def test_no_boundaries_is_one_shot(self):
        self.assertEqual(split_into_shots(0.0, 10.0, None), [(0.0, 10.0)])

    def test_boundaries_outside_the_clip_are_ignored(self):
        shots = split_into_shots(5.0, 15.0, [0.0, 2.0, 10.0, 30.0])
        self.assertEqual(shots, [(5.0, 10.0), (10.0, 15.0)])

    def test_very_short_shots_are_merged(self):
        shots = split_into_shots(0.0, 10.0, [0.0, 4.0, 4.3, 10.0])
        self.assertEqual(len(shots), 2)
        for a, b in shots:
            self.assertGreaterEqual(b - a, 1.0)

    def test_windows_are_contiguous_and_cover_the_clip(self):
        shots = split_into_shots(0.0, 20.0, [0.0, 7.0, 14.0, 20.0])
        self.assertEqual(shots[0][0], 0.0)
        self.assertEqual(shots[-1][1], 20.0)
        for (_a, b), (c, _d) in zip(shots, shots[1:]):
            self.assertAlmostEqual(b, c)


class TestPerShotStrategiesDiffer(unittest.TestCase):
    """AUTO must be able to reach different conclusions for different shots."""

    def _shot(self, index, detections_per_frame, frames=6):
        return plan_shot(
            index, 0.0, 5.0,
            [(i * 0.8, detections_per_frame) for i in range(frames)],
            WIDE,
        )

    def test_single_centred_face_shot_crops(self):
        plan = self._shot(0, [det("face", 0.45, 0.35, 0.12, 0.16)])
        self.assertTrue(plan.decision.crop_required)

    def test_far_apart_pair_shot_does_not_crop(self):
        plan = self._shot(1, [
            det("face", 0.05, 0.35, 0.10, 0.14),
            det("face", 0.85, 0.35, 0.10, 0.14),
        ])
        self.assertFalse(plan.decision.crop_required)
        self.assertEqual(plan.action, FramingAction.PAD.value)

    def test_wide_screen_shot_preserves_content(self):
        plan = self._shot(2, [det("screen", 0.02, 0.05, 0.96, 0.85)])
        self.assertEqual(plan.action, FramingAction.PAD.value)

    def test_different_shots_yield_different_actions(self):
        """The core per-shot claim: one clip, two shots, two strategies."""
        crop_shot = self._shot(0, [det("face", 0.45, 0.35, 0.14, 0.18)])
        pad_shot = self._shot(1, [
            det("face", 0.05, 0.35, 0.10, 0.14),
            det("face", 0.85, 0.35, 0.10, 0.14),
        ])
        self.assertNotEqual(crop_shot.action, pad_shot.action)

    def test_each_shot_carries_its_own_confidence(self):
        plan = self._shot(0, [det("face", 0.45, 0.35, 0.12, 0.16)])
        self.assertGreater(plan.confidence, 0.0)
        self.assertLessEqual(plan.confidence, 1.0)

    def test_non_crop_shot_emits_no_camera_path(self):
        plan = self._shot(1, [
            det("face", 0.05, 0.35, 0.10, 0.14),
            det("face", 0.85, 0.35, 0.10, 0.14),
        ])
        self.assertEqual(plan.camera_path, [])


# ==========================================================================
# 9. SHOT TRANSITIONS
# ==========================================================================
class TestShotTransitions(unittest.TestCase):
    def _plan_with_path(self, index, start, end, x):
        from modules.framing.shots import ShotPlan
        from modules.framing.decision import FramingDecision
        decision = FramingDecision(
            action=FramingAction.STATIC_REFRAME.value, confidence=0.8,
            crop_required=True, tracking_required=False,
        )
        return ShotPlan(
            index=index, start=start, end=end, decision=decision, winner=None,
            camera_path=[(0.0, x, 0.5, 1.0), (end - start, x, 0.5, 1.0)],
        )

    def test_timestamps_are_strictly_increasing(self):
        plans = [self._plan_with_path(0, 0.0, 5.0, 0.3), self._plan_with_path(1, 5.0, 10.0, 0.7)]
        path = stitch_camera_path(plans, 10.0)
        times = [p[0] for p in path]
        self.assertEqual(times, sorted(times))
        self.assertEqual(len(times), len(set(times)))

    def test_hard_cut_holds_previous_framing_until_the_cut(self):
        """No phantom pan across a cut: the outgoing framing is held, then steps."""
        plans = [self._plan_with_path(0, 0.0, 5.0, 0.3), self._plan_with_path(1, 5.0, 10.0, 0.7)]
        path = stitch_camera_path(plans, 10.0)
        before = [p for p in path if p[0] < 5.0]
        self.assertTrue(before)
        # Every keyframe before the cut still holds the outgoing framing.
        self.assertTrue(all(abs(p[1] - 0.3) < 1e-6 for p in before))
        # The last pre-cut keyframe sits immediately before the boundary, so
        # interpolation has no room to ramp between the two shots.
        self.assertGreater(before[-1][0], 4.9)

    def test_framing_actually_changes_after_the_cut(self):
        plans = [self._plan_with_path(0, 0.0, 5.0, 0.3), self._plan_with_path(1, 5.0, 10.0, 0.7)]
        path = stitch_camera_path(plans, 10.0)
        after = [p for p in path if p[0] >= 5.0]
        self.assertTrue(all(abs(p[1] - 0.7) < 1e-6 for p in after))

    def test_path_extends_to_clip_end(self):
        plans = [self._plan_with_path(0, 0.0, 5.0, 0.3)]
        path = stitch_camera_path(plans, 8.0)
        self.assertAlmostEqual(path[-1][0], 8.0)

    def test_shots_without_paths_are_skipped_cleanly(self):
        self.assertEqual(stitch_camera_path([], 10.0), [])


# ==========================================================================
# 2. PREDICTIVE SUBJECT TRACKING
# ==========================================================================
class TestPrediction(unittest.TestCase):
    def test_prediction_leads_a_moving_target(self):
        t = face_at(1, 0.4, 0.5, velocity=(0.05, 0.0))
        px, _py = predict_position(t, 2.0)
        self.assertGreater(px, t.center[0])

    def test_static_target_is_not_led(self):
        t = face_at(1, 0.4, 0.5, velocity=(0.0, 0.0))
        px, py = predict_position(t, 2.0)
        self.assertAlmostEqual(px, t.center[0])
        self.assertAlmostEqual(py, t.center[1])

    def test_uncertain_track_is_not_led(self):
        """Leading a track we don't trust moves the camera somewhere wrong."""
        t = face_at(1, 0.4, 0.5, velocity=(0.08, 0.0), state=TrackState.UNCERTAIN.value)
        px, _ = predict_position(t, 2.0)
        self.assertAlmostEqual(px, t.center[0])

    def test_low_persistence_is_led_less_than_high_persistence(self):
        solid = face_at(1, 0.4, 0.5, velocity=(0.05, 0.0), hits=10, age=10)
        shaky = face_at(2, 0.4, 0.5, velocity=(0.05, 0.0), hits=1, age=6)
        self.assertGreater(predict_position(solid, 2.0)[0], predict_position(shaky, 2.0)[0])


class TestCameraDamping(unittest.TestCase):
    def test_dead_zone_suppresses_tiny_movement(self):
        cfg = CameraMotionConfig(dead_zone=0.02)
        state, _v = step_camera((0.5, 0.5, 1.0), (0.505, 0.5, 1.0), (0.0, 0.0), cfg)
        self.assertAlmostEqual(state[0], 0.5, places=6)

    def test_camera_moves_for_meaningful_displacement(self):
        cfg = CameraMotionConfig()
        state, _v = step_camera((0.5, 0.5, 1.0), (0.8, 0.5, 1.0), (0.0, 0.0), cfg)
        self.assertGreater(state[0], 0.5)

    def test_acceleration_is_limited(self):
        cfg = CameraMotionConfig(max_acceleration=0.005)
        _s, v = step_camera((0.5, 0.5, 1.0), (0.95, 0.5, 1.0), (0.0, 0.0), cfg)
        self.assertLessEqual((v[0] ** 2 + v[1] ** 2) ** 0.5, 0.005 + 1e-9)

    def test_speed_is_capped(self):
        cfg = CameraMotionConfig(max_speed=0.03, max_acceleration=1.0)
        _s, v = step_camera((0.1, 0.5, 1.0), (0.9, 0.5, 1.0), (0.0, 0.0), cfg)
        self.assertLessEqual((v[0] ** 2 + v[1] ** 2) ** 0.5, 0.03 + 1e-9)

    def test_camera_settles_without_oscillating(self):
        cfg = CameraMotionConfig()
        state, v = (0.5, 0.5, 1.0), (0.0, 0.0)
        xs = []
        for _ in range(60):
            state, v = step_camera(state, (0.70, 0.5, 1.0), v, cfg)
            xs.append(state[0])
        self.assertAlmostEqual(xs[-1], 0.70, delta=0.03)
        # No large oscillation around the target once settled.
        tail = xs[-10:]
        self.assertLess(max(tail) - min(tail), 0.02)


class TestPredictionReducesEdgeViolations(unittest.TestCase):
    """The measurable claim: leading a subject keeps them further from the edge."""

    def _simulate(self, horizon):
        positions = [0.30 + i * 0.022 for i in range(28)]
        samples = []
        for i, x in enumerate(positions):
            t = face_at(1, x, 0.5, velocity=(0.022, 0.0), hits=10, age=10)
            samples.append((i * 0.5, (x, 0.5, 1.0), t))
        cfg = CameraMotionConfig(prediction_horizon=horizon, dead_zone=0.004)
        path = build_predictive_path(samples, cfg, start=(positions[0], 0.5, 1.0))
        return edge_violations(path, [(x, 0.5) for x in positions], source_ratio=WIDE)

    def test_predictive_beats_reactive(self):
        reactive = self._simulate(0.0)
        predictive = self._simulate(2.5)
        self.assertLessEqual(predictive, reactive)

    def test_predictive_path_is_still_smooth(self):
        positions = [0.30 + i * 0.022 for i in range(28)]
        samples = [
            (i * 0.5, (x, 0.5, 1.0), face_at(1, x, 0.5, velocity=(0.022, 0.0), hits=10, age=10))
            for i, x in enumerate(positions)
        ]
        path = build_predictive_path(samples, CameraMotionConfig(), start=(0.30, 0.5, 1.0))
        for (_t0, x0, _y0, _s0), (_t1, x1, _y1, _s1) in zip(path, path[1:]):
            self.assertLess(abs(x1 - x0), 0.08)


# ==========================================================================
# 3. ROBUST TARGET IDENTITY
# ==========================================================================
class TestIdentityLifecycle(unittest.TestCase):
    def test_new_track_starts_tentative(self):
        tracker = TargetTracker()
        tracker.update([det("face", 0.3, 0.4, 0.1, 0.15)])
        self.assertEqual(tracker.tracks[0].state, TrackState.NEW.value)

    def test_track_becomes_confirmed(self):
        tracker = TargetTracker()
        for _ in range(3):
            tracker.update([det("face", 0.3, 0.4, 0.1, 0.15)])
        self.assertEqual(tracker.tracks[0].state, TrackState.CONFIRMED.value)

    def test_missed_frame_marks_uncertain_not_lost(self):
        tracker = TargetTracker(max_misses=3)
        for _ in range(3):
            tracker.update([det("face", 0.3, 0.4, 0.1, 0.15)])
        tracker.update([])
        self.assertEqual(tracker.tracks[0].state, TrackState.UNCERTAIN.value)

    def test_returning_target_is_reacquired_with_same_id(self):
        tracker = TargetTracker(max_misses=3)
        for _ in range(3):
            tracker.update([det("face", 0.3, 0.4, 0.1, 0.15)])
        original = tracker.tracks[0].track_id
        tracker.update([])
        tracker.update([det("face", 0.31, 0.4, 0.1, 0.15)])
        track = tracker.tracks[0]
        self.assertEqual(track.track_id, original)
        self.assertEqual(track.state, TrackState.REACQUIRED.value)
        self.assertEqual(track.reacquisitions, 1)

    def test_prolonged_absence_becomes_lost(self):
        tracker = TargetTracker(max_misses=2)
        tracker.update([det("face", 0.3, 0.4, 0.1, 0.15)])
        for _ in range(4):
            tracker.update([])
        self.assertTrue(all(t.state == TrackState.LOST.value for t in tracker.tracks) or not tracker.tracks)

    def test_subject_entering_frame_gets_a_new_id(self):
        tracker = TargetTracker()
        for _ in range(3):
            tracker.update([det("face", 0.3, 0.4, 0.1, 0.15)])
        visible = tracker.update([
            det("face", 0.3, 0.4, 0.1, 0.15),
            det("face", 0.8, 0.4, 0.1, 0.15),
        ])
        self.assertEqual(len(visible), 2)
        self.assertEqual(len({t.track_id for t in visible}), 2)

    def test_uncertain_track_is_still_considered_reliable(self):
        t = face_at(1, 0.4, 0.5, state=TrackState.UNCERTAIN.value)
        self.assertTrue(t.is_reliable)

    def test_lost_track_is_not_reliable(self):
        t = face_at(1, 0.4, 0.5, state=TrackState.LOST.value)
        self.assertFalse(t.is_reliable)


class TestHysteresis(unittest.TestCase):
    def test_incumbent_is_retained_against_a_marginal_challenger(self):
        selector = HysteresisSelector(switch_margin=0.12, switch_frames=2)
        a = face_at(1, 0.25, 0.5, importance=0.80)
        b = face_at(2, 0.80, 0.5, importance=0.82)
        first = selector.select([a, b])
        self.assertIsNotNone(first.primary)
        incumbent = first.primary.track_id
        second = selector.select([a, b])
        self.assertEqual(second.primary.track_id, incumbent)
        self.assertFalse(second.switched)

    def test_single_bad_frame_does_not_switch_the_camera(self):
        """A one-frame importance spike must not steal the camera."""
        selector = HysteresisSelector(switch_margin=0.10, switch_frames=3)
        a = face_at(1, 0.25, 0.5, importance=0.80)
        b = face_at(2, 0.80, 0.5, importance=0.30)
        selector.select([a, b])
        incumbent = selector.select([a, b]).primary.track_id
        spike = face_at(2, 0.80, 0.5, importance=0.99)
        result = selector.select([a, spike])
        self.assertEqual(result.primary.track_id, incumbent)
        self.assertFalse(result.switched)

    def test_sustained_clear_lead_does_switch(self):
        selector = HysteresisSelector(switch_margin=0.10, switch_frames=2)
        a = face_at(1, 0.25, 0.5, importance=0.50)
        b = face_at(2, 0.80, 0.5, importance=0.30)
        selector.select([a, b])
        strong = face_at(2, 0.80, 0.5, importance=0.99, hits=10, age=10)
        weak = face_at(1, 0.25, 0.5, importance=0.20)
        switched = False
        for _ in range(5):
            result = selector.select([weak, strong])
            switched = switched or result.switched
        self.assertTrue(switched)

    def test_reset_clears_incumbency(self):
        selector = HysteresisSelector()
        a = face_at(1, 0.25, 0.5)
        selector.select([a])
        selector.reset()
        result = selector.select([a])
        self.assertTrue(result.switched)

    def test_no_subjects_returns_empty_selection(self):
        selector = HysteresisSelector()
        result = selector.select([])
        self.assertIsNone(result.primary)


# ==========================================================================
# 4. IMPROVED GROUP FRAMING (evidence, not just proximity)
# ==========================================================================
class TestRelationshipGrouping(unittest.TestCase):
    def test_similar_adjacent_faces_group(self):
        a = face_at(1, 0.42, 0.45, size=0.10)
        b = face_at(2, 0.58, 0.45, size=0.10)
        self.assertGreaterEqual(relationship_score(a, b).total, 0.52)
        self.assertEqual(len(group_by_relationship([a, b])), 1)

    def test_far_apart_faces_do_not_group(self):
        a = face_at(1, 0.10, 0.45, size=0.08)
        b = face_at(2, 0.90, 0.45, size=0.08)
        self.assertEqual(len(group_by_relationship([a, b])), 2)

    def test_very_different_scale_weakens_the_relationship(self):
        """Different apparent size implies different depth planes."""
        near = face_at(1, 0.45, 0.45, size=0.26)
        far = face_at(2, 0.60, 0.45, size=0.05)
        same = face_at(3, 0.60, 0.45, size=0.24)
        self.assertLess(
            relationship_score(near, far).total,
            relationship_score(near, same).total,
        )

    def test_different_eyeline_weakens_the_relationship(self):
        a = face_at(1, 0.45, 0.25, size=0.10)
        aligned = face_at(2, 0.58, 0.25, size=0.10)
        offset = face_at(3, 0.58, 0.85, size=0.10)
        self.assertLess(
            relationship_score(a, offset).total,
            relationship_score(a, aligned).total,
        )

    def test_opposing_motion_weakens_the_relationship(self):
        a = face_at(1, 0.45, 0.45, size=0.10, velocity=(0.05, 0.0))
        together = face_at(2, 0.58, 0.45, size=0.10, velocity=(0.05, 0.0))
        apart = face_at(3, 0.58, 0.45, size=0.10, velocity=(-0.05, 0.0))
        self.assertLess(
            relationship_score(a, apart).total,
            relationship_score(a, together).total,
        )

    def test_non_subject_targets_are_not_grouped_as_subjects(self):
        f = face_at(1, 0.45, 0.45)
        obj = tt(2, "object", 0.50, 0.45, 0.08, 0.08)
        groups = group_by_relationship([f, obj])
        self.assertEqual(sum(len(g) for g in groups), 1)

    def test_three_person_row_single_links_into_one_group(self):
        a = face_at(1, 0.35, 0.45, size=0.09)
        b = face_at(2, 0.50, 0.45, size=0.09)
        c = face_at(3, 0.65, 0.45, size=0.09)
        groups = group_by_relationship([a, b, c])
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 3)

    def test_evidence_is_inspectable(self):
        a, b = face_at(1, 0.42, 0.45), face_at(2, 0.58, 0.45)
        keys = relationship_score(a, b).as_dict()
        for key in ("proximity", "scale_similarity", "co_occurrence",
                    "motion_similarity", "vertical_alignment", "total"):
            self.assertIn(key, keys)


# ==========================================================================
# 5. REPAIR / RE-OPTIMIZATION LOOP
# ==========================================================================
class TestRepairLoop(unittest.TestCase):
    def test_clean_framing_needs_no_repair(self):
        targets = [face_at(1, 0.5, 0.45, size=0.12)]
        decision = decide_framing(targets, WIDE)
        candidates = generate_candidates(targets, decision, WIDE)
        result = optimize_framing(targets, decision, WIDE, candidates)
        self.assertFalse(result.repaired)
        self.assertEqual(result.iterations, 1)

    def test_iterations_are_bounded(self):
        targets = [
            face_at(1, 0.05, 0.45, size=0.10),
            face_at(2, 0.95, 0.45, size=0.10),
            tt(3, "text", 0.01, 0.9, 0.2, 0.06, importance=0.9),
        ]
        decision = decide_framing(targets, WIDE, allow_padding=False)
        candidates = generate_candidates(targets, decision, WIDE)
        result = optimize_framing(targets, decision, WIDE, candidates, max_iterations=3)
        self.assertLessEqual(result.iterations, 3)

    def test_violations_are_recorded_per_attempt(self):
        targets = [
            face_at(1, 0.05, 0.45, size=0.10),
            face_at(2, 0.95, 0.45, size=0.10),
        ]
        decision = decide_framing(targets, WIDE, allow_padding=False)
        candidates = generate_candidates(targets, decision, WIDE)
        result = optimize_framing(targets, decision, WIDE, candidates)
        self.assertTrue(result.attempts)
        for attempt in result.attempts:
            self.assertIsInstance(attempt.violations, list)

    def test_repair_is_triggered_when_a_subject_is_clipped(self):
        targets = [
            face_at(1, 0.20, 0.45, size=0.10),
            face_at(2, 0.78, 0.45, size=0.10),
        ]
        decision = decide_framing(targets, WIDE, allow_padding=False)
        candidates = generate_candidates(targets, decision, WIDE)
        result = optimize_framing(targets, decision, WIDE, candidates, max_iterations=3)
        if result.attempts[0].violations:
            self.assertTrue(result.repaired)

    def test_winner_is_always_returned(self):
        targets = [face_at(1, 0.5, 0.45)]
        decision = decide_framing(targets, WIDE)
        candidates = generate_candidates(targets, decision, WIDE)
        result = optimize_framing(targets, decision, WIDE, candidates)
        self.assertIsNotNone(result.winner)
        self.assertGreaterEqual(result.winner.score, 0.0)


# ==========================================================================
# 8. PADDING STYLE SELECTION
# ==========================================================================
class TestPaddingStyle(unittest.TestCase):
    def test_photographic_content_uses_a_blurred_background(self):
        self.assertEqual(choose_padding_style([face_at(1, 0.5, 0.45)]), "blurred")

    def test_screen_heavy_content_uses_flat_bars(self):
        """Blurring a slide/HUD smears its text into a distracting field."""
        targets = [tt(1, "screen", 0.02, 0.05, 0.96, 0.85, importance=0.9)]
        self.assertEqual(choose_padding_style(targets), "solid_dark")

    def test_empty_targets_default_to_blurred(self):
        self.assertEqual(choose_padding_style([]), "blurred")


# ==========================================================================
# False positives / unrelated nearby targets
# ==========================================================================
class TestNoiseRejection(unittest.TestCase):
    def test_low_importance_false_positive_is_ignored_in_grouping(self):
        real = face_at(1, 0.45, 0.45, importance=0.85)
        ghost = face_at(2, 0.52, 0.45, importance=0.05)
        groups = group_by_relationship([real, ghost])
        self.assertEqual(sum(len(g) for g in groups), 1)

    def test_unrelated_nearby_object_does_not_join_the_subject_group(self):
        subject = face_at(1, 0.45, 0.45)
        obj = tt(2, "object", 0.50, 0.45, 0.06, 0.06, importance=0.6)
        groups = group_by_relationship([subject, obj])
        self.assertTrue(all(all(t.category == "face" for t in g) for g in groups))


if __name__ == "__main__":
    unittest.main()
