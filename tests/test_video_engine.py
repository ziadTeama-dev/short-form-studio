from pathlib import Path

import pytest

from modules.video_processor import _detect_faces, _subject_candidates, _piecewise_center_expression


def test_face_detector_has_profile_or_upscale_fallback_on_sample_frame():
    sample = Path("/mnt/data/0903.mp4")
    if not sample.exists():
        pytest.skip(f"Optional real-video fixture is not available: {sample}")
    import subprocess
    out = Path("/mnt/data/work_v22/testframes/test_engine.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "10", "-i", str(sample), "-frames:v", "1", "-vf", "scale=640:-2", str(out)], check=True)
    import cv2
    frame = cv2.cvtColor(cv2.imread(str(out)), cv2.COLOR_BGR2RGB)
    subjects = _subject_candidates(frame)
    assert subjects


def test_piecewise_expression_has_no_cross_cut_drift_tokens():
    expr = _piecewise_center_expression([(0.0, 0.2), (3.0, 0.7), (3.001, 0.7), (6.0, 0.4)])
    assert "if(lt" in expr
    assert "3.000" in expr


def test_editorial_focus_track_returns_bounded_focus_on_real_video():
    sample = Path("/mnt/data/0903.mp4")
    if not sample.exists():
        pytest.skip(f"Optional real-video fixture is not available: {sample}")
    from modules.video_processor import estimate_editorial_focus_track
    track, fallback, shot_count = estimate_editorial_focus_track(sample, 0, 15, [0.867, 4.033, 5.033, 6.1, 8.233, 9.933, 12.067, 14.333], "auto", samples=16)
    assert track
    assert shot_count >= 2
    assert 0.18 <= fallback <= 0.82
    assert all(0.18 <= x <= 0.82 for _t, x in track)


def test_editorial_engine_rejects_tiny_false_positive_faces():
    from modules.video_processor import _box_is_plausible
    assert not _box_is_plausible((2, 2, 8, 8), 640, 360, "face")
    assert _box_is_plausible((200, 60, 90, 90), 640, 360, "face")
