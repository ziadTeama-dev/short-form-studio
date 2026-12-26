import numpy as np

from modules.reframing import CameraState, VisualTarget, classify_content, policy_for_mode, choose_focus, optimize_crop


def test_content_classifier_prefers_screen_when_screen_signal_is_strong():
    mode, conf = classify_content("auto", [0, 0, 1], [0.2, 0.8, 0.9], [0.1, 0.2])
    assert mode == "screen"
    assert conf > 0.7


def test_policy_is_different_for_sports_and_talking_head():
    sports = policy_for_mode("sports")
    talking = policy_for_mode("talking_head")
    assert sports.preserve_wide
    assert sports.weights["motion"] > talking.weights["motion"]


def test_2d_focus_can_preserve_screen_over_face():
    frame_w, frame_h = 1280, 720
    policy = policy_for_mode("screen")
    targets = [
        VisualTarget(1, "face", (20, 150, 200, 220), .9, .8),
        VisualTarget(2, "screen", (420, 80, 720, 500), .95, .95),
    ]
    x, y, scale = choose_focus(targets, policy, frame_w, frame_h)
    assert 0.35 < x < 0.75
    assert 0.35 < y < 0.75
    assert 1.0 <= scale <= 1.18


def test_optimize_crop_limits_camera_movement():
    policy = policy_for_mode("sports")
    prev = CameraState(.50, .50, 1.00)
    desired = CameraState(.95, .90, 1.15)
    result = optimize_crop(desired, [], 1920, 1080, policy, prev)
    assert abs(result.center_x - prev.center_x) <= 0.0701
    assert abs(result.center_y - prev.center_y) <= 0.0526
    assert abs(result.scale - prev.scale) <= 0.0451
