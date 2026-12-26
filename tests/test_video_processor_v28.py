"""End-to-end tests for the v28 process_clip additions.

These build a real synthetic source video with ffmpeg (a tone / silence /
tone audio pattern under a synthetic test-pattern video track) and run the
*actual* render pipeline against it — not mocks — so a broken filter-graph
string would fail here the same way it would on a real clip.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from modules.ffmpeg_utils import probe_media
from modules.video_processor import ProcessClipResult, process_clip

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not available in this environment")
class TestProcessClipV28(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "source.mp4"
        # 16s clip: 6s tone, 3s true silence, 7s tone. The 3s gap is well
        # above the default 1.2s cut threshold; the tone segments are not.
        cmd = [
            FFMPEG, "-y", "-hide_banner", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=16",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=7",
            "-filter_complex", "[1:a][2:a][3:a]concat=n=3:v=0:a=1[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(cls.source),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _out(self, name: str) -> Path:
        return Path(self.tmp.name) / name

    def test_default_behaviour_is_unchanged_full_duration(self):
        """normalize_loudness defaults True but must never change duration;
        tighten_pacing defaults False so a plain call behaves like pre-v28."""
        out = self._out("default.mp4")
        result = process_clip(
            self.source, out, 0.0, 16.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="center",
        )
        self.assertEqual(result, str(out))  # backward-compatible str return
        meta = probe_media(out)
        self.assertAlmostEqual(meta["duration"], 16.0, delta=0.2)
        self.assertTrue(meta["has_audio"])

    def test_return_details_reports_no_cuts_by_default(self):
        out = self._out("default_details.mp4")
        result = process_clip(
            self.source, out, 0.0, 16.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="center", return_details=True,
        )
        self.assertIsInstance(result, ProcessClipResult)
        self.assertFalse(result.jump_cuts_applied)
        self.assertEqual(result.seconds_removed_by_pacing, 0.0)
        self.assertAlmostEqual(result.duration, 16.0, delta=0.2)

    def test_tighten_pacing_removes_the_internal_silence(self):
        out = self._out("tightened.mp4")
        result = process_clip(
            self.source, out, 0.0, 16.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="center",
            tighten_pacing=True, return_details=True,
        )
        self.assertTrue(result.jump_cuts_applied)
        # ~3s gap minus 2x default pad (0.12s) should be removed.
        self.assertGreater(result.seconds_removed_by_pacing, 2.0)
        self.assertLess(result.seconds_removed_by_pacing, 3.0)
        # Output should genuinely be shorter, not just report a shorter number.
        meta = probe_media(out)
        self.assertLess(meta["duration"], 15.0)
        self.assertTrue(meta["has_audio"])

    def test_tighten_pacing_is_a_noop_when_no_long_gap_exists(self):
        # First 5s of the source is uninterrupted tone.
        out = self._out("notrim.mp4")
        result = process_clip(
            self.source, out, 0.0, 5.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="center",
            tighten_pacing=True, return_details=True,
        )
        self.assertFalse(result.jump_cuts_applied)
        self.assertAlmostEqual(result.duration, 5.0, delta=0.2)

    def test_loudness_normalization_can_be_disabled(self):
        out = self._out("no_loudnorm.mp4")
        result = process_clip(
            self.source, out, 0.0, 5.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="center",
            normalize_loudness=False, return_details=True,
        )
        self.assertAlmostEqual(result.duration, 5.0, delta=0.2)
        self.assertTrue(Path(out).exists())


if __name__ == "__main__":
    unittest.main()
