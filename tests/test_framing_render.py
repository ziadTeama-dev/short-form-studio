"""Integration tests for the framing decision layer's render paths.

These render real video and inspect output *pixels*. That matters here more
than usual: the central claim of this feature is "content that used to be
destroyed is now preserved", and the only honest way to check that is to look
for the content in the rendered frame. A test asserting "ffmpeg exited 0"
would pass identically whether the padding filter worked or silently cropped.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2

from modules.ffmpeg_utils import probe_media
from modules.framing import FramingAction
from modules.video_processor import (
    _video_filter_padded,
    plan_framing,
    process_clip,
)

FFMPEG = shutil.which("ffmpeg")


def _count_color(img, channel: int) -> int:
    """Count strongly-saturated pixels of one BGR channel."""
    others = [c for c in (0, 1, 2) if c != channel]
    mask = (img[:, :, channel] > 150)
    for c in others:
        mask &= (img[:, :, c] < 90)
    return int(mask.sum())


@unittest.skipUnless(FFMPEG, "ffmpeg not available in this environment")
class TestPaddingPreservesContent(unittest.TestCase):
    """A 16:9 source with two markers near opposite edges.

    Geometry: the widest possible full-height 9:16 crop keeps ~31.6% of the
    source width, so no crop placement can contain both markers. This is the
    case the pre-decision engine had no way to represent.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "wide.mp4"
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x203040:size=1280x720:rate=15:duration=5",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
                "-filter_complex",
                "[0:v]drawbox=x=120:y=280:w=140:h=140:color=0xff3333:t=fill,"
                "drawbox=x=1020:y=280:w=140:h=140:color=0x33ff33:t=fill[v]",
                "-map", "[v]", "-map", "1:a",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", str(cls.source),
            ],
            check=True, capture_output=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _frame_of(self, video_path: Path):
        png = Path(self.tmp.name) / (video_path.stem + ".png")
        subprocess.run(
            [FFMPEG, "-y", "-hide_banner", "-v", "error", "-ss", "2",
             "-i", str(video_path), "-frames:v", "1", str(png)],
            check=True, capture_output=True,
        )
        img = cv2.imread(str(png))
        self.assertIsNotNone(img)
        return img

    def test_auto_mode_preserves_both_edge_subjects(self):
        out = Path(self.tmp.name) / "auto.mp4"
        process_clip(
            self.source, out, 0.0, 5.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="auto", content_type=None,
        )
        img = self._frame_of(out)
        self.assertGreater(_count_color(img, 2), 300, "red subject was lost")
        self.assertGreater(_count_color(img, 1), 300, "green subject was lost")

    def test_output_is_still_correct_platform_dimensions(self):
        out = Path(self.tmp.name) / "auto_dims.mp4"
        process_clip(
            self.source, out, 0.0, 5.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="auto", content_type=None,
        )
        meta = probe_media(out)
        self.assertEqual((meta["width"], meta["height"]), (1080, 1920))
        self.assertTrue(meta["has_audio"])

    def test_legacy_explicit_mode_is_not_overruled(self):
        """A caller who explicitly asked for a face crop still gets one.

        The decision layer is scoped to AUTO on purpose: silently converting
        an explicit mode into padding would be a backward-compatibility break,
        not an improvement.
        """
        out = Path(self.tmp.name) / "legacy.mp4"
        process_clip(
            self.source, out, 0.0, 5.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="smooth_face", content_type="podcast",
        )
        img = self._frame_of(out)
        # The crop lands mid-frame, so both edge markers are (correctly) gone.
        self.assertEqual(_count_color(img, 2), 0)
        self.assertEqual(_count_color(img, 1), 0)

    def test_plan_framing_returns_a_non_crop_decision_for_this_source(self):
        decision, telemetry = plan_framing(self.source, 0.0, 5.0)
        self.assertIsNotNone(decision)
        self.assertIn(decision.action, {
            FramingAction.PAD.value, FramingAction.PRESERVE_ORIGINAL.value,
        })
        self.assertEqual(telemetry["source_ratio"], 1.7778)
        self.assertGreater(telemetry["frames_analyzed"], 0)

    def test_plan_framing_telemetry_is_populated(self):
        _decision, telemetry = plan_framing(self.source, 0.0, 5.0)
        for key in ("source_ratio", "frames_analyzed", "tracks", "crop_necessity", "action", "reason"):
            self.assertIn(key, telemetry)


@unittest.skipUnless(FFMPEG, "ffmpeg not available in this environment")
class TestAlreadyVerticalIsPreserved(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "vertical.mp4"
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=15:duration=5",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", str(cls.source),
            ],
            check=True, capture_output=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vertical_source_decision_is_preserve(self):
        decision, _telemetry = plan_framing(self.source, 0.0, 5.0)
        self.assertIsNotNone(decision)
        self.assertEqual(decision.action, FramingAction.PRESERVE_ORIGINAL.value)
        self.assertFalse(decision.crop_required)

    def test_vertical_source_still_renders_at_target_dimensions(self):
        out = Path(self.tmp.name) / "vert_out.mp4"
        process_clip(
            self.source, out, 0.0, 5.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="auto", content_type=None,
        )
        meta = probe_media(out)
        self.assertEqual((meta["width"], meta["height"]), (1080, 1920))


class TestPaddedFilterString(unittest.TestCase):
    def test_blur_variant_uses_split_and_overlay(self):
        vf = _video_filter_padded(1280, 720, 1080, 1920, blur_background=True)
        self.assertIn("split=2", vf)
        self.assertIn("boxblur", vf)
        self.assertIn("overlay=", vf)
        self.assertIn("setsar=1", vf)

    def test_plain_variant_uses_pad(self):
        vf = _video_filter_padded(1280, 720, 1080, 1920, blur_background=False)
        self.assertIn("pad=1080:1920", vf)
        self.assertNotIn("boxblur", vf)

    def test_foreground_fits_entirely(self):
        vf = _video_filter_padded(1280, 720, 1080, 1920, blur_background=True)
        # "decrease" is what guarantees the whole source fits inside the canvas;
        # "increase" on the foreground would crop it and defeat the point.
        self.assertIn("force_original_aspect_ratio=decrease", vf)


if __name__ == "__main__":
    unittest.main()
