"""Tests for YouTube download resilience (retry on transient failures).

These mock the network boundary only -- the retry/backoff/classification
logic itself runs for real. Requires yt-dlp and youtube-transcript-api to
import modules.youtube_handler at all (see requirements.txt).
"""
import unittest
from unittest.mock import MagicMock, patch

from modules.youtube_handler import _is_transient_download_error, download_video, get_video_info


class TestTransientErrorClassification(unittest.TestCase):
    def test_network_failures_are_transient(self):
        for message in (
            "HTTP Error 503: Service Unavailable",
            "The read operation timed out",
            "Connection reset by peer",
            "HTTP Error 429: Too Many Requests",
            "unable to download video data",
            "EOF occurred in violation of protocol",
            "HTTP Error 500: Internal Server Error",
            "Remote end closed connection without response",
        ):
            self.assertTrue(_is_transient_download_error(Exception(message)), message)

    def test_permanent_failures_are_not_transient(self):
        for message in (
            "ERROR: Private video. Sign in if you have been granted access",
            "ERROR: Video unavailable",
            "This video has been removed by the uploader",
            "Join this channel to get access to members-only content",
            "Sign in to confirm your age",
            "The uploader has not made this video available in your country",
            "ERROR: is not a valid URL",
            "Unsupported URL: https://example.com/whatever",
        ):
            self.assertFalse(_is_transient_download_error(Exception(message)), message)

    def test_permanent_markers_win_over_overlapping_transient_substrings(self):
        # A geo-blocked video can surface as a 403 alongside wording that
        # also appears in transient HTTP errors -- the permanent marker
        # must take precedence so it isn't retried pointlessly.
        exc = Exception("HTTP Error 403: not available in your country")
        self.assertFalse(_is_transient_download_error(exc))

    def test_unrecognized_error_is_not_retried(self):
        # Conservative default: don't burn time retrying something we can't
        # confidently call transient.
        self.assertFalse(_is_transient_download_error(Exception("something totally unexpected")))


class TestDownloadVideoRetries(unittest.TestCase):
    def test_succeeds_without_retry_when_first_attempt_works(self):
        with patch("modules.youtube_handler._download_video_once", return_value="/tmp/ok.mp4") as once, \
             patch("modules.youtube_handler.time.sleep") as sleep:
            result = download_video("https://youtube.com/watch?v=abcdefghijk", "/tmp/out.mp4")
        self.assertEqual(result, "/tmp/ok.mp4")
        self.assertEqual(once.call_count, 1)
        sleep.assert_not_called()

    def test_retries_transient_failure_then_succeeds(self):
        attempts = {"n": 0}

        def flaky(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Failed to download video: HTTP Error 503: Service Unavailable")
            return "/tmp/ok.mp4"

        with patch("modules.youtube_handler._download_video_once", side_effect=flaky), \
             patch("modules.youtube_handler.time.sleep") as sleep:
            result = download_video("https://youtube.com/watch?v=abcdefghijk", "/tmp/out.mp4", retries=2)
        self.assertEqual(result, "/tmp/ok.mp4")
        self.assertEqual(attempts["n"], 2)
        sleep.assert_called_once()

    def test_permanent_failure_is_not_retried(self):
        with patch("modules.youtube_handler._download_video_once",
                   side_effect=RuntimeError("Failed to download video: Private video")) as once, \
             patch("modules.youtube_handler.time.sleep") as sleep:
            with self.assertRaises(RuntimeError):
                download_video("https://youtube.com/watch?v=abcdefghijk", "/tmp/out.mp4", retries=3)
        self.assertEqual(once.call_count, 1, "a permanent failure must fail fast")
        sleep.assert_not_called()

    def test_gives_up_after_configured_retries(self):
        with patch("modules.youtube_handler._download_video_once",
                   side_effect=RuntimeError("Connection reset by peer")) as once, \
             patch("modules.youtube_handler.time.sleep"):
            with self.assertRaises(RuntimeError):
                download_video("https://youtube.com/watch?v=abcdefghijk", "/tmp/out.mp4", retries=2)
        self.assertEqual(once.call_count, 3)  # initial attempt + 2 retries

    def test_backoff_is_exponential(self):
        with patch("modules.youtube_handler._download_video_once",
                   side_effect=RuntimeError("Connection reset by peer")), \
             patch("modules.youtube_handler.time.sleep") as sleep:
            with self.assertRaises(RuntimeError):
                download_video("https://youtube.com/watch?v=abcdefghijk", "/tmp/out.mp4", retries=3)
        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertEqual(len(delays), 3)
        for earlier, later in zip(delays, delays[1:]):
            self.assertGreater(later, earlier)

    def test_retries_zero_means_single_attempt(self):
        with patch("modules.youtube_handler._download_video_once",
                   side_effect=RuntimeError("Connection reset by peer")) as once, \
             patch("modules.youtube_handler.time.sleep"):
            with self.assertRaises(RuntimeError):
                download_video("https://youtube.com/watch?v=abcdefghijk", "/tmp/out.mp4", retries=0)
        self.assertEqual(once.call_count, 1)


class TestGetVideoInfoRetries(unittest.TestCase):
    def _ydl_returning(self, info):
        ydl = MagicMock()
        ydl.__enter__.return_value.extract_info.return_value = info
        return ydl

    def test_retries_transient_then_succeeds(self):
        calls = {"n": 0}

        def flaky(_options):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("HTTP Error 503: Service Unavailable")
            return self._ydl_returning({"id": "abc", "title": "T", "duration": 60})

        with patch("modules.youtube_handler.yt_dlp.YoutubeDL", side_effect=flaky), \
             patch("modules.youtube_handler.time.sleep"):
            info = get_video_info("https://youtube.com/watch?v=abcdefghijk", retries=2)
        self.assertEqual(info["title"], "T")
        self.assertEqual(calls["n"], 2)

    def test_permanent_failure_fails_fast(self):
        with patch("modules.youtube_handler.yt_dlp.YoutubeDL",
                   side_effect=RuntimeError("Video unavailable")) as ydl, \
             patch("modules.youtube_handler.time.sleep") as sleep:
            with self.assertRaises(RuntimeError):
                get_video_info("https://youtube.com/watch?v=abcdefghijk", retries=3)
        self.assertEqual(ydl.call_count, 1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()

class TestMissingOptionalDependencyMessages(unittest.TestCase):
    def test_missing_yt_dlp_is_reported_with_install_command(self):
        import modules.youtube_handler as youtube

        class MissingYoutubeDL:
            def __init__(self, *_args, **_kwargs):
                raise RuntimeError(
                    "YouTube download support requires yt-dlp. Install declared dependencies with `pip install -r requirements.txt`."
                )

        class FakeModule:
            YoutubeDL = MissingYoutubeDL

        with patch.object(youtube, "yt_dlp", FakeModule()), patch.object(youtube.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "requires yt-dlp.*pip install -r requirements"):
                youtube.get_video_info("https://youtube.com/watch?v=abcdefghijk", retries=0)

    def test_missing_transcript_api_is_reported_with_install_command(self):
        import modules.youtube_handler as youtube

        with patch.object(youtube, "YouTubeTranscriptApi", None):
            with self.assertRaisesRegex(RuntimeError, "requires youtube-transcript-api.*pip install -r requirements"):
                youtube.get_transcript("abcdefghijk")
