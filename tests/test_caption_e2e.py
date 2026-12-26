from pathlib import Path
import subprocess

import pytest

from modules.caption_engine import caption_config_for_preset
from modules.video_processor import process_clip
from modules.ffmpeg_utils import find_ffmpeg


def test_caption_engine_renders_end_to_end(tmp_path: Path):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("FFmpeg not available")
    source = tmp_path / "source.mp4"
    out = tmp_path / "captioned.mp4"
    subprocess.run([
        ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=0x111827:s=540x960:r=24:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=6",
        "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", str(source)
    ], check=True)
    transcript = [{
        "start": 0.2, "duration": 4.2, "text": "THIS IS A TEST OF WORD TIMING",
        "words": [
            {"word": "THIS", "start": 0.2, "end": 0.65},
            {"word": "IS", "start": 0.65, "end": 0.95},
            {"word": "A", "start": 0.95, "end": 1.2},
            {"word": "TEST", "start": 1.2, "end": 1.65},
            {"word": "OF", "start": 1.65, "end": 1.95},
            {"word": "WORD", "start": 1.95, "end": 2.4},
            {"word": "TIMING", "start": 2.4, "end": 3.0},
        ],
    }]
    process_clip(
        source, out, 0, 6,
        transcript=transcript,
        add_captions=True,
        caption_style="viral",
        caption_layout=caption_config_for_preset("viral").layout,
        platform="tiktok",
        reframing_strategy="center",
    )
    assert out.exists() and out.stat().st_size > 10_000


def test_arabic_rtl_captions_preserve_unicode_and_are_burned_in(tmp_path: Path):
    """Exercise Unicode, word timings, RTL font selection, and actual FFmpeg output."""
    import cv2
    import numpy as np

    from modules.captions.config import build_config
    from modules.captions.engine import CaptionEngine
    from modules.subtitles import transcript_to_srt, transcript_to_vtt

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("FFmpeg not available")

    arabic_words = [
        {"word": "أهلاً", "start": 0.45, "end": 0.85},
        {"word": "بكم", "start": 0.85, "end": 1.15},
        {"word": "في", "start": 1.15, "end": 1.35},
        {"word": "اختبار", "start": 1.35, "end": 1.85},
        {"word": "الترجمة", "start": 1.85, "end": 2.5},
    ]
    transcript = [{
        "start": 0.45,
        "duration": 2.05,
        "text": "أهلاً بكم في اختبار الترجمة",
        "words": arabic_words,
    }]

    cfg = build_config(preset="clean", language="ar", uppercase=False)
    assert cfg.is_rtl
    assert cfg.font_family == "Amiri"
    built = CaptionEngine(cfg).build(transcript, 0, 6)
    assert "أهلاً" in built.ass_text and "الترجمة" in built.ass_text
    assert "Dialogue:" in built.ass_text
    # The events should carry actual word timing, not one untimed phrase.
    assert len(built.cards) >= 1
    assert all(word.end > word.start for card in built.cards for word in card.words)

    srt = transcript_to_srt(transcript, 0, 6)
    vtt = transcript_to_vtt(transcript, 0, 6)
    assert "أهلاً" in srt and "الترجمة" in srt
    assert "أهلاً" in vtt and "الترجمة" in vtt
    assert "00:00:00," in srt
    assert "00:00:00." in vtt

    source = tmp_path / "arabic_source.mp4"
    output = tmp_path / "arabic_captioned.mp4"
    subprocess.run([
        ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=0x111827:s=540x960:r=24:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=6",
        "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", str(source)
    ], check=True, capture_output=True)

    process_clip(
        source, output, 0, 6, transcript=transcript,
        add_captions=True, caption_preset="clean", caption_layout="static_sentence",
        caption_language="auto", platform="tiktok", reframing_strategy="center",
    )
    assert output.exists() and output.stat().st_size > 10_000

    # Compare pixels against the uncaptioned solid source. A nontrivial
    # difference confirms the subtitle filter really burned glyphs into video.
    rendered_frame = tmp_path / "arabic_rendered.png"
    early_frame = tmp_path / "arabic_before_caption.png"
    for timestamp, frame_path in ((1.5, rendered_frame), (0.2, early_frame)):
        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-ss", str(timestamp), "-i", str(output),
            "-frames:v", "1", str(frame_path),
        ], check=True, capture_output=True)
    frame = cv2.imread(str(rendered_frame))
    early = cv2.imread(str(early_frame))
    assert frame is not None and early is not None
    background_bgr = np.array([39, 24, 17], dtype=np.int16)  # source color 0x111827
    changed_pixels = np.max(np.abs(frame.astype(np.int16) - background_bgr), axis=2) > 35
    early_changed_pixels = np.max(np.abs(early.astype(np.int16) - background_bgr), axis=2) > 35
    assert int(changed_pixels.sum()) > 1_000, "Arabic captions did not visibly render"
    assert int(early_changed_pixels.sum()) < 1_000, "caption appeared before its first word timestamp"
