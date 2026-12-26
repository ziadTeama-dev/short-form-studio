"""Check required runtime tools and Python packages for the clip studio."""
from __future__ import annotations

import importlib
import sys

from modules.ffmpeg_utils import find_ffmpeg, find_ffprobe


def main() -> int:
    errors: list[str] = []
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    print("FFmpeg          :", ffmpeg or "NOT FOUND")
    print("FFprobe         :", ffprobe or "NOT FOUND")
    if not ffmpeg:
        errors.append("FFmpeg is required. Install it and ensure it is on PATH.")
    if not ffprobe:
        errors.append("FFprobe is required. Install it and ensure it is on PATH.")

    required_modules = (
        ("Streamlit", "streamlit"),
        ("Google GenAI SDK", "google.genai"),
        ("YouTube downloader", "yt_dlp"),
        ("YouTube transcript API", "youtube_transcript_api"),
        ("Pydantic", "pydantic"),
        ("OpenCV", "cv2"),
        ("Pillow", "PIL"),
        ("NumPy", "numpy"),
        ("python-dotenv", "dotenv"),
        ("Faster Whisper", "faster_whisper"),
    )
    for label, module_name in required_modules:
        try:
            imported = importlib.import_module(module_name)
            version = getattr(imported, "__version__", None)
            print(f"{label:18}:", f"OK ({version})" if version else "OK")
        except Exception as exc:
            print(f"{label:18}:", f"MISSING / ERROR ({exc})")
            errors.append(f"{label} dependency is unavailable: {exc}")

    if errors:
        print("\nEnvironment check failed:")
        for error in errors:
            print(f"  - {error}")
        print("\nInstall declared dependencies with: python -m pip install -r requirements.txt")
        return 1

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
