"""Platform-specific vertical video profiles and caption safe-zone settings."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformProfile:
    key: str
    label: str
    width: int
    height: int
    aspect_ratio: tuple[int, int]
    caption_margin_v: int
    caption_max_lines: int
    caption_max_words_per_line: int
    caption_max_chars_per_line: int
    description: str
    ai_guidance: str


PLATFORM_PROFILES: dict[str, PlatformProfile] = {
    "tiktok": PlatformProfile(
        key="tiktok", label="TikTok", width=1080, height=1920,
        aspect_ratio=(9, 16), caption_margin_v=660, caption_max_lines=2,
        caption_max_words_per_line=4, caption_max_chars_per_line=26,
        description="9:16 full-screen vertical export with a conservative lower safe zone.",
        ai_guidance=("Fast, punchy, conversational packaging. Prefer curiosity-driven hooks, "
                      "concise captions, and a natural comment-focused CTA. Avoid hashtag stuffing."),
    ),
    "instagram": PlatformProfile(
        key="instagram", label="Instagram Reels", width=1080, height=1920,
        aspect_ratio=(9, 16), caption_margin_v=600, caption_max_lines=2,
        caption_max_words_per_line=4, caption_max_chars_per_line=28,
        description="9:16 Reels export with captions kept away from the lower UI area.",
        ai_guidance=("Social and shareable packaging. Prefer a clean hook, save/share language when natural, "
                      "and a small set of topic-relevant hashtags."),
    ),
    "youtube_shorts": PlatformProfile(
        key="youtube_shorts", label="YouTube Shorts", width=1080, height=1920,
        aspect_ratio=(9, 16), caption_margin_v=560, caption_max_lines=2,
        caption_max_words_per_line=4, caption_max_chars_per_line=30,
        description="1080p 9:16 Shorts export with a conservative caption safe zone.",
        ai_guidance=("Searchable, clear packaging. Prefer an explicit title, strong first-line hook, "
                      "keyword-rich but natural captions, and focused hashtags."),
    ),
}


def get_platform_profile(key: str) -> PlatformProfile:
    normalized = str(key).strip().lower()
    try:
        return PLATFORM_PROFILES[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported platform: {key}") from exc
