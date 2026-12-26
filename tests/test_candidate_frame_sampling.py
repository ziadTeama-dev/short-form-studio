from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from modules.video_processor import sample_candidate_frames


class FakeCapture:
    def __init__(self, _path):
        self.timestamp_ms = 0.0
        self.released = False
        self.read_count = 0

    def isOpened(self):
        return True

    def set(self, _prop, value):
        self.timestamp_ms = value
        return True

    def read(self):
        self.read_count += 1
        # Mild timestamp-dependent variation makes each frame deterministic.
        frame = np.full((72, 128, 3), int((self.timestamp_ms / 1000) % 200), dtype=np.uint8)
        return True, frame

    def release(self):
        self.released = True


def test_candidate_frames_are_labeled_with_id_and_source_timestamp(tmp_path: Path):
    captures = []

    def make_capture(path):
        capture = FakeCapture(path)
        captures.append(capture)
        return capture

    candidates = [SimpleNamespace(candidate_id=7, start_time=10.0, end_time=30.0)]
    with patch("modules.video_processor.cv2.VideoCapture", side_effect=make_capture):
        evidence = sample_candidate_frames(
            "synthetic.mp4", candidates, tmp_path,
            shot_boundaries=[0.0, 20.0, 40.0], max_candidates=1,
            frames_per_candidate=2, max_frames=2,
        )
    assert len(evidence) == 2
    assert all(item["candidate_id"] == 7 for item in evidence)
    assert all(10 <= item["timestamp"] <= 30 for item in evidence)
    assert all(Path(item["path"]).is_file() for item in evidence)
    assert len(captures) == 1
    assert captures[0].released


def test_candidate_frame_budget_is_bounded(tmp_path: Path):
    candidates = [SimpleNamespace(candidate_id=i, start_time=i * 10.0, end_time=i * 10.0 + 8.0) for i in range(1, 20)]
    capture = FakeCapture("fake")
    with patch("modules.video_processor.cv2.VideoCapture", return_value=capture):
        evidence = sample_candidate_frames(
            "synthetic.mp4", candidates, tmp_path,
            max_candidates=10, frames_per_candidate=3, max_frames=5,
        )
    assert len(evidence) <= 5


def test_three_frame_configuration_samples_opening_middle_and_payoff(tmp_path: Path):
    capture = FakeCapture("fake")
    candidate = SimpleNamespace(candidate_id=31, start_time=10.0, end_time=30.0)
    with patch("modules.video_processor.cv2.VideoCapture", return_value=capture):
        evidence = sample_candidate_frames(
            "synthetic.mp4", [candidate], tmp_path,
            frames_per_candidate=3, max_frames=3, max_candidates=1,
        )
    assert len(evidence) == 3
    timestamps = [item["timestamp"] for item in evidence]
    assert timestamps == sorted(timestamps)
    assert timestamps[0] < 15 and 18 <= timestamps[1] <= 22 and timestamps[2] > 25


def test_three_frame_configuration_can_anchor_middle_sample_near_shot_cut(tmp_path: Path):
    capture = FakeCapture("fake")
    candidate = SimpleNamespace(candidate_id=32, start_time=10.0, end_time=30.0)
    with patch("modules.video_processor.cv2.VideoCapture", return_value=capture):
        evidence = sample_candidate_frames(
            "synthetic.mp4", [candidate], tmp_path,
            shot_boundaries=[20.0], frames_per_candidate=3, max_frames=3,
            max_candidates=1,
        )
    assert len(evidence) == 3
    assert abs(evidence[1]["timestamp"] - 20.12) < 0.02


def test_shot_cut_near_end_does_not_make_timestamps_out_of_order(tmp_path: Path):
    capture = FakeCapture("fake")
    candidate = SimpleNamespace(candidate_id=33, start_time=10.0, end_time=30.0)
    with patch("modules.video_processor.cv2.VideoCapture", return_value=capture):
        evidence = sample_candidate_frames(
            "synthetic.mp4", [candidate], tmp_path,
            shot_boundaries=[28.0], frames_per_candidate=3, max_frames=3,
            max_candidates=1,
        )
    timestamps = [item["timestamp"] for item in evidence]
    assert timestamps == sorted(timestamps)
