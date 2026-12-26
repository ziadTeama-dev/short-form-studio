"""Tests for the opt-in audio cleanup (denoise + rumble highpass).

The integration test here does real signal analysis rather than just
asserting ffmpeg exited 0: it renders the same noisy source twice (cleanup
off vs on), decodes both to raw PCM, and compares per-frequency-band energy.
That's the only way to confirm the filters actually do what they claim --
an "it rendered successfully" assertion would pass just as happily if the
filter chain were silently a no-op, and a naive "output is quieter"
assertion would pass if it simply destroyed the speech too.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.audio_engine import clean_audio_filter, loudnorm_filter
from modules.video_processor import process_clip

FFMPEG = shutil.which("ffmpeg")


class TestCleanAudioFilterString(unittest.TestCase):
    def test_contains_highpass_and_denoise(self):
        expr = clean_audio_filter()
        self.assertIn("highpass=", expr)
        self.assertIn("afftdn=", expr)

    def test_highpass_comes_before_denoise(self):
        expr = clean_audio_filter()
        self.assertLess(expr.index("highpass"), expr.index("afftdn"))

    def test_custom_parameters_are_applied(self):
        expr = clean_audio_filter(highpass_hz=120, noise_floor_db=-30)
        self.assertIn("highpass=f=120", expr)
        self.assertIn("afftdn=nf=-30", expr)

    def test_default_highpass_is_below_vocal_range(self):
        # Must not eat fundamental vocal frequencies (a bass voice reaches
        # down to roughly 85Hz).
        expr = clean_audio_filter()
        hz = int(expr.split("highpass=f=")[1].split(",")[0])
        self.assertLessEqual(hz, 85)

    def test_is_independent_of_loudnorm(self):
        self.assertNotIn("loudnorm", clean_audio_filter())
        self.assertNotIn("afftdn", loudnorm_filter())


@unittest.skipUnless(FFMPEG, "ffmpeg not available in this environment")
class TestCleanAudioActuallyReducesNoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / "noisy.mp4"
        # A 300Hz tone (stand-in for speech) + white noise + 40Hz rumble.
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=10",
                "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=10",
                "-f", "lavfi", "-i", "anoisesrc=amplitude=0.25:sample_rate=48000:duration=10:color=white",
                "-f", "lavfi", "-i", "sine=frequency=40:sample_rate=48000:duration=10",
                "-filter_complex", "[1:a][2:a][3:a]amix=inputs=3:duration=shortest:weights=1 1 0.8[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                str(cls.source),
            ],
            check=True, capture_output=True,
        )

        def render(name, clean):
            out = Path(cls.tmp.name) / name
            process_clip(
                cls.source, out, 0.0, 9.0, transcript=None, add_captions=False,
                platform="tiktok", reframing_strategy="center", content_type="podcast",
                normalize_loudness=False,  # isolate cleanup from leveling
                clean_audio=clean,
            )
            return out

        cls.dirty_path = render("dirty.mp4", False)
        cls.clean_path = render("cleaned.mp4", True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def _load_audio(path):
        result = subprocess.run(
            [FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
            capture_output=True,
        )
        return np.frombuffer(result.stdout, dtype=np.float32)

    @staticmethod
    def _band_energy(signal, lo, hi, sr=48000):
        spectrum = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), 1 / sr)
        mask = (freqs >= lo) & (freqs < hi)
        return float(np.sqrt((spectrum[mask] ** 2).sum()))

    def setUp(self):
        dirty = self._load_audio(self.dirty_path)
        clean = self._load_audio(self.clean_path)
        n = min(len(dirty), len(clean))
        self.assertGreater(n, 48000, "decoded audio unexpectedly short")
        self.dirty, self.clean = dirty[:n], clean[:n]

    def test_sub_80hz_rumble_is_substantially_reduced(self):
        dirty_e = self._band_energy(self.dirty, 10, 80)
        clean_e = self._band_energy(self.clean, 10, 80)
        reduction_db = 20 * np.log10(max(clean_e, 1e-9) / max(dirty_e, 1e-9))
        self.assertLess(reduction_db, -10.0, f"rumble only reduced by {reduction_db:.1f} dB")

    def test_high_frequency_hiss_is_reduced(self):
        dirty_e = self._band_energy(self.dirty, 4000, 20000)
        clean_e = self._band_energy(self.clean, 4000, 20000)
        reduction_db = 20 * np.log10(max(clean_e, 1e-9) / max(dirty_e, 1e-9))
        self.assertLess(reduction_db, -5.0, f"hiss only reduced by {reduction_db:.1f} dB")

    def test_speech_band_signal_is_preserved(self):
        # The whole point: noise drops, the actual content does NOT. Without
        # this, a filter that simply attenuated everything would pass the
        # two tests above.
        dirty_e = self._band_energy(self.dirty, 250, 350)
        clean_e = self._band_energy(self.clean, 250, 350)
        change_db = 20 * np.log10(max(clean_e, 1e-9) / max(dirty_e, 1e-9))
        self.assertGreater(change_db, -2.0, f"speech band lost {abs(change_db):.1f} dB -- too much")

    def test_cleanup_does_not_change_clip_duration(self):
        from modules.ffmpeg_utils import probe_media
        self.assertAlmostEqual(
            probe_media(self.dirty_path)["duration"],
            probe_media(self.clean_path)["duration"],
            delta=0.2,
        )


if __name__ == "__main__":
    unittest.main()
