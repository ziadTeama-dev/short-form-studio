from modules.video_processor import _face_priority_score, _choose_auto_reframing_strategy, estimate_focus_track

def test_motion_can_beat_larger_static_face():
    assert _face_priority_score(0.008, 0.60, 0.15, 0.9) > _face_priority_score(0.025, 0.05, 0.15, 0.9)

def test_multi_person_auto_strategy():
    assert _choose_auto_reframing_strategy(0.50, 2, 0.70) == "dynamic_face"
    assert _choose_auto_reframing_strategy(0.80, 2, 0.70) == "hybrid"

def test_center_mode_is_file_independent():
    track, focus = estimate_focus_track("missing-file.mp4", 0, 10, strategy="center")
    assert track == [] and focus == 0.5
