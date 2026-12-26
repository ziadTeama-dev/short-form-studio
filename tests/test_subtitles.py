import re
import tempfile
import unittest
from pathlib import Path

from modules.subtitles import (
    format_srt_timestamp,
    format_vtt_timestamp,
    transcript_to_srt,
    transcript_to_vtt,
    write_sidecar_captions,
)


def _make_transcript():
    # A 12-second clip window starting at absolute t=100 in the source.
    # Word-level timestamps mimic what faster-whisper produces.
    return [
        {
            "start": 100.0, "duration": 2.0, "text": "This is a great clip",
            "words": [
                {"word": "This", "start": 100.0, "end": 100.3},
                {"word": "is", "start": 100.3, "end": 100.5},
                {"word": "a", "start": 100.5, "end": 100.6},
                {"word": "great", "start": 100.6, "end": 101.0},
                {"word": "clip.", "start": 101.0, "end": 101.4},
            ],
        },
        {
            # A 2s pause here (101.4 -> 103.4) then more speech.
            "start": 103.4, "duration": 2.5, "text": "watch until the end",
            "words": [
                {"word": "watch", "start": 103.4, "end": 103.7},
                {"word": "until", "start": 103.7, "end": 104.0},
                {"word": "the", "start": 104.0, "end": 104.2},
                {"word": "end.", "start": 104.2, "end": 104.6},
            ],
        },
    ]


class TestTimestampFormatting(unittest.TestCase):
    def test_srt_format(self):
        self.assertEqual(format_srt_timestamp(0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(65.5), "00:01:05,500")
        self.assertEqual(format_srt_timestamp(3661.001), "01:01:01,001")

    def test_vtt_format(self):
        self.assertEqual(format_vtt_timestamp(0), "00:00:00.000")
        self.assertEqual(format_vtt_timestamp(65.5), "00:01:05.500")


class TestTranscriptToSrt(unittest.TestCase):
    def setUp(self):
        self.transcript = _make_transcript()

    def test_produces_clip_relative_zero_based_cues(self):
        srt = transcript_to_srt(self.transcript, clip_start=100.0, clip_end=105.0)
        self.assertTrue(srt.startswith("1\n"))
        # First cue must start at/after 0.000, well within the clip.
        first_cue_line = srt.splitlines()[1]
        self.assertRegex(first_cue_line, r"00:00:00,\d{3} --> 00:00:0\d,\d{3}")
        self.assertIn("This is a great clip.", srt)
        self.assertIn("watch until the end.", srt)

    def test_cues_are_sequentially_numbered(self):
        srt = transcript_to_srt(self.transcript, clip_start=100.0, clip_end=105.0)
        indices = re.findall(r"^(\d+)$", srt, flags=re.MULTILINE)
        self.assertEqual(indices, [str(i) for i in range(1, len(indices) + 1)])

    def test_cue_times_are_monotonic_and_within_clip(self):
        srt = transcript_to_srt(self.transcript, clip_start=100.0, clip_end=105.0)
        pairs = re.findall(r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})", srt)

        def to_seconds(ts: str) -> float:
            h, m, rest = ts.split(":")
            s, ms = rest.split(",")
            return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

        last_end = -1.0
        for start_ts, end_ts in pairs:
            start, end = to_seconds(start_ts), to_seconds(end_ts)
            self.assertGreaterEqual(start, last_end - 0.01)
            self.assertGreater(end, start)
            self.assertLessEqual(end, 5.01)  # clip is 5s long (100 -> 105)
            last_end = end

    def test_empty_transcript_yields_empty_document(self):
        self.assertEqual(transcript_to_srt([], clip_start=0.0, clip_end=10.0), "")
        self.assertEqual(transcript_to_srt(None, clip_start=0.0, clip_end=10.0), "")

    def test_window_outside_transcript_is_empty(self):
        self.assertEqual(transcript_to_srt(self.transcript, clip_start=500.0, clip_end=510.0), "")


class TestTranscriptToVtt(unittest.TestCase):
    def test_starts_with_webvtt_header(self):
        vtt = transcript_to_vtt(_make_transcript(), clip_start=100.0, clip_end=105.0)
        self.assertTrue(vtt.startswith("WEBVTT\n"))
        self.assertIn("-->", vtt)

    def test_empty_transcript_is_just_header(self):
        vtt = transcript_to_vtt([], clip_start=0.0, clip_end=10.0)
        self.assertEqual(vtt.strip(), "WEBVTT")


class TestWriteSidecarCaptions(unittest.TestCase):
    def test_writes_srt_and_vtt_next_to_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "clip_01_tiktok_abc123.mp4"
            clip_path.write_bytes(b"fake mp4 bytes")
            written = write_sidecar_captions(_make_transcript(), 100.0, 105.0, clip_path)
            self.assertIn("srt", written)
            self.assertIn("vtt", written)
            self.assertTrue(Path(written["srt"]).exists())
            self.assertTrue(Path(written["vtt"]).exists())
            self.assertEqual(Path(written["srt"]).name, "clip_01_tiktok_abc123.srt")
            self.assertEqual(Path(written["vtt"]).name, "clip_01_tiktok_abc123.vtt")

    def test_skips_writing_when_no_captions_in_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "clip_02_tiktok_abc123.mp4"
            written = write_sidecar_captions([], 0.0, 10.0, clip_path)
            self.assertEqual(written, {})
            self.assertFalse((Path(tmp) / "clip_02_tiktok_abc123.srt").exists())

    def test_only_requested_formats_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = Path(tmp) / "clip_03.mp4"
            written = write_sidecar_captions(_make_transcript(), 100.0, 105.0, clip_path, formats=("srt",))
            self.assertEqual(set(written), {"srt"})


if __name__ == "__main__":
    unittest.main()
