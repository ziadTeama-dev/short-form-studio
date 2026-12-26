import unittest
from modules.youtube_handler import canonicalize_youtube_url, extract_video_id

VIDEO_ID = "abcdefghijk"

class TestYouTubeURLValidation(unittest.TestCase):
    def test_supported_urls_canonicalize(self):
        for url in (
            f"https://www.youtube.com/watch?v={VIDEO_ID}",
            f"https://youtu.be/{VIDEO_ID}",
            f"https://youtube.com/shorts/{VIDEO_ID}",
            f"https://m.youtube.com/embed/{VIDEO_ID}",
        ):
            self.assertEqual(extract_video_id(url), VIDEO_ID)
            self.assertEqual(canonicalize_youtube_url(url), f"https://www.youtube.com/watch?v={VIDEO_ID}")

    def test_rejects_untrusted_or_ambiguous_urls(self):
        for url in (
            f"https://youtube.com.evil.example/watch?v={VIDEO_ID}",
            f"https://evil.example/?url=https://youtube.com/watch?v={VIDEO_ID}",
            f"https://user:pass@youtube.com/watch?v={VIDEO_ID}",
            f"https://youtube.com/watch?v={VIDEO_ID}&v=zzzzzzzzzzz",
            f"https://youtube.com/watch?v={VIDEO_ID}&redirect=https://evil.example",
            f"javascript://youtube.com/watch?v={VIDEO_ID}",
            f"https://youtube.com.evil/watch?v={VIDEO_ID}",
            VIDEO_ID,
        ):
            with self.subTest(url=url):
                self.assertIsNone(extract_video_id(url))
                self.assertIsNone(canonicalize_youtube_url(url))

if __name__ == "__main__":
    unittest.main()
