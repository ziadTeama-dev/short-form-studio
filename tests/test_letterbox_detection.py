"""Tests for letterbox/pillarbox bar detection and stripping.

Every test here builds real synthetic video with ffmpeg and runs the real
detector/renderer -- no mocking of the ffmpeg calls -- since the entire
point of this feature is pixel-accurate coordinate behavior that a mock
can't meaningfully verify.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.ffmpeg_utils import detect_letterbox_bars, probe_media
from modules.video_processor import process_clip

FFMPEG = shutil.which("ffmpeg")


@unittest.skipUnless(FFMPEG, "ffmpeg not available in this environment")
class TestDetectLetterboxBars(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, name: str, vf: str, size: str, duration: int = 6) -> Path:
        path = Path(self.tmp.name) / name
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=15:duration={duration}",
                "-vf", vf,
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path),
            ],
            check=True, capture_output=True,
        )
        return path

    def test_top_bottom_bars_detected_exactly(self):
        path = self._build("letterbox.mp4", "pad=1920:1280:0:100:color=black", "1920x1080")
        meta = probe_media(path)
        result = detect_letterbox_bars(path, 0.0, 6.0, meta["width"], meta["height"])
        self.assertEqual(result, (1920, 1080, 0, 100))

    def test_left_right_bars_detected_exactly(self):
        path = self._build("pillarbox.mp4", "pad=1920:1920:420:0:color=black", "1080x1920")
        meta = probe_media(path)
        result = detect_letterbox_bars(path, 0.0, 6.0, meta["width"], meta["height"])
        self.assertEqual(result, (1080, 1920, 420, 0))

    def test_no_bars_returns_none(self):
        path = self._build("plain.mp4", "null", "1280x720")
        meta = probe_media(path)
        result = detect_letterbox_bars(path, 0.0, 6.0, meta["width"], meta["height"])
        self.assertIsNone(result)

    def test_tiny_bars_below_min_threshold_are_ignored(self):
        # A 2px bar is noise-sized, not a real letterbox -- should be ignored
        # given the default min_bar_px (6).
        path = self._build("tinybar.mp4", "pad=1280:724:0:2:color=black", "1280x720")
        meta = probe_media(path)
        result = detect_letterbox_bars(path, 0.0, 6.0, meta["width"], meta["height"], min_bar_px=6)
        self.assertIsNone(result)

    def test_asymmetric_bars_detected(self):
        # 60px on top, 140px on bottom -- not a centered pad.
        path = self._build("asym.mp4", "pad=1920:1280:0:60:color=black", "1920x1080")
        meta = probe_media(path)
        result = detect_letterbox_bars(path, 0.0, 6.0, meta["width"], meta["height"])
        self.assertIsNotNone(result)
        crop_w, crop_h, crop_x, crop_y = result
        self.assertEqual(crop_y, 60)
        self.assertEqual(crop_h, 1080)


@unittest.skipUnless(FFMPEG, "ffmpeg not available in this environment")
class TestLetterboxStrippingEndToEnd(unittest.TestCase):
    """Renders a real letterboxed clip through process_clip and inspects
    actual output pixels -- not just that it didn't crash -- to confirm the
    bars are genuinely gone and the smart-crop stayed coordinate-consistent.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "letterboxed.mp4"
        # Background is dark gray (0x202020, luma ~32) -- NOT black -- so a
        # brightness check can distinguish "real content" from "black bar"
        # (a solid-black background would make this test unable to tell the
        # difference between "bars stripped" and "bars still there").
        # A bright marker sits inside the actual content area at a known
        # position; if coordinates stay consistent end-to-end, it must
        # still be visible (and not smeared to the wrong place) afterward.
        cmd = [
            FFMPEG, "-y", "-hide_banner", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x202020:size=1920x1080:rate=15:duration=8",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
            "-filter_complex",
            "[0:v]drawbox=x=1350:y=440:w=140:h=140:color=0xffee00:t=fill,"
            "pad=1920:1350:0:135:color=black[v]",
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(cls.source),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_output_has_no_black_bars_and_marker_is_still_visible(self):
        out_path = Path(self.tmp.name) / "rendered.mp4"
        result = process_clip(
            self.source, out_path, 0.0, 8.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="smooth_face", content_type="animation",
            return_details=True,
        )
        self.assertTrue(Path(out_path).exists())
        out_meta = probe_media(out_path)
        self.assertEqual((out_meta["width"], out_meta["height"]), (1080, 1920))

        frame_path = Path(self.tmp.name) / "check.png"
        subprocess.run(
            [FFMPEG, "-y", "-hide_banner", "-v", "error", "-ss", "4", "-i", str(out_path),
             "-frames:v", "1", str(frame_path)],
            check=True, capture_output=True,
        )
        import cv2
        img = cv2.imread(str(frame_path))
        self.assertIsNotNone(img)

        # Black bars would read near-0 brightness; the real background is ~32.
        top_brightness = img[:20].mean()
        bottom_brightness = img[-20:].mean()
        self.assertGreater(top_brightness, 15, "top rows look like a black bar, not the real background")
        self.assertGreater(bottom_brightness, 15, "bottom rows look like a black bar, not the real background")

        # The bright yellow marker must still be present somewhere in frame.
        yellow_mask = (img[:, :, 0] < 80) & (img[:, :, 1] > 180) & (img[:, :, 2] > 180)
        self.assertGreater(int(yellow_mask.sum()), 500, "marker not found in rendered output")

    def test_content_aware_engine_also_strips_bars(self):
        # The animation content_type above already exercises the
        # content-aware (non-editorial) engine's letterbox path; this
        # repeats the no-black-bars check with a face-centric content_type
        # to confirm the editorial engine's path strips them too.
        out_path = Path(self.tmp.name) / "rendered_editorial.mp4"
        process_clip(
            self.source, out_path, 0.0, 8.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="smooth_face", content_type="podcast",
        )
        frame_path = Path(self.tmp.name) / "check2.png"
        subprocess.run(
            [FFMPEG, "-y", "-hide_banner", "-v", "error", "-ss", "4", "-i", str(out_path),
             "-frames:v", "1", str(frame_path)],
            check=True, capture_output=True,
        )
        import cv2
        img = cv2.imread(str(frame_path))
        self.assertGreater(img[:20].mean(), 15)
        self.assertGreater(img[-20:].mean(), 15)


if __name__ == "__main__":
    unittest.main()
