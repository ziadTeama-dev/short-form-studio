import unittest

from modules.platforms import PLATFORM_PROFILES, get_platform_profile


class PlatformTests(unittest.TestCase):
    def test_supported_platforms_have_vertical_profiles(self):
        self.assertEqual(set(PLATFORM_PROFILES), {"tiktok", "instagram", "youtube_shorts"})
        for key, profile in PLATFORM_PROFILES.items():
            self.assertEqual((profile.width, profile.height), (1080, 1920))
            self.assertEqual(profile.aspect_ratio, (9, 16))
            self.assertGreaterEqual(profile.caption_max_lines, 1)
            self.assertGreaterEqual(profile.caption_max_words_per_line, 1)
            self.assertGreaterEqual(profile.caption_max_chars_per_line, 1)
            self.assertTrue(profile.ai_guidance.strip())

    def test_platform_lookup_is_case_insensitive(self):
        self.assertEqual(get_platform_profile("TikTok").key, "tiktok")
        self.assertEqual(get_platform_profile("INSTAGRAM").key, "instagram")
        self.assertEqual(get_platform_profile("YouTube_Shorts").key, "youtube_shorts")


if __name__ == "__main__":
    unittest.main()
