import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.thumbnail import (
    _get_face_cascade,
    _sample_timestamps,
    extract_cover_frame,
    pick_cover_frame_timestamp,
    score_face_presence,
    score_frame,
    score_sharpness,
)

FFMPEG = shutil.which("ffmpeg")


def _sharp_frame() -> np.ndarray:
    # High-frequency checkerboard -> high Laplacian variance.
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[::2, ::2] = 255
    frame[1::2, 1::2] = 255
    return frame


def _blurry_frame() -> np.ndarray:
    # Flat gray -> ~zero Laplacian variance.
    return np.full((200, 200, 3), 128, dtype=np.uint8)


class TestScoring(unittest.TestCase):
    def test_sharper_frame_scores_higher(self):
        self.assertGreater(score_sharpness(_sharp_frame()), score_sharpness(_blurry_frame()))

    def test_blank_frame_has_no_face(self):
        self.assertEqual(score_face_presence(_blurry_frame()), 0.0)

    def test_face_cascade_loads(self):
        # Environment sanity check: bundled opencv haar cascade must load.
        self.assertIsNotNone(_get_face_cascade())

    def test_score_frame_combines_both_signals(self):
        s = score_frame(_sharp_frame())
        self.assertGreater(s, 0.0)


class TestSampleTimestamps(unittest.TestCase):
    def test_returns_requested_count_or_fewer(self):
        ts = _sample_timestamps(30.0, 7)
        self.assertLessEqual(len(ts), 7)
        self.assertGreater(len(ts), 0)

    def test_all_within_clip_bounds(self):
        ts = _sample_timestamps(12.0, 7)
        for t in ts:
            self.assertGreater(t, 0.0)
            self.assertLess(t, 12.0)

    def test_biased_toward_first_55_percent(self):
        ts = _sample_timestamps(20.0, 10)
        early = [t for t in ts if t <= 11.0]
        self.assertGreater(len(early), len(ts) / 2)

    def test_sorted_output(self):
        ts = _sample_timestamps(15.0, 5)
        self.assertEqual(ts, sorted(ts))

    def test_short_clip_does_not_crash(self):
        ts = _sample_timestamps(0.3, 7)
        self.assertTrue(all(t > 0 for t in ts))


@unittest.skipUnless(FFMPEG, "ffmpeg not available in this environment")
class TestCoverFrameIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.video_path = Path(self.tmp.name) / "synthetic.mp4"
        # 6s synthetic clip: a moving gradient so different timestamps differ visually.
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=6",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", str(self.video_path),
            ],
            check=True, capture_output=True,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_pick_cover_frame_timestamp_returns_candidate_in_range(self):
        best = pick_cover_frame_timestamp(self.video_path, 0.5, 5.5, candidate_count=5)
        self.assertIsNotNone(best)
        self.assertGreaterEqual(best.timestamp, 0.5)
        self.assertLessEqual(best.timestamp, 5.5)

    def test_extract_cover_frame_writes_valid_jpg(self):
        out_path = Path(self.tmp.name) / "cover.jpg"
        result = extract_cover_frame(self.video_path, 0.5, 5.5, out_path, candidate_count=5)
        self.assertEqual(result, str(out_path))
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 500)

    def test_extract_cover_frame_respects_width_scaling(self):
        import cv2
        out_path = Path(self.tmp.name) / "cover_scaled.jpg"
        extract_cover_frame(self.video_path, 0.5, 5.5, out_path, candidate_count=3, width=160)
        img = cv2.imread(str(out_path))
        self.assertIsNotNone(img)
        self.assertEqual(img.shape[1], 160)


if __name__ == "__main__":
    unittest.main()
