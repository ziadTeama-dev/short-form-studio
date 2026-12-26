"""Pixel-level test proving a mixed AUTO framing plan affects each real shot."""
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import pytest

from modules.ffmpeg_utils import find_ffmpeg, find_ffprobe, probe_media
from modules.video_processor import process_clip

FFMPEG = find_ffmpeg()


def _count_channel(img, channel: int) -> int:
    mask = img[:, :, channel] > 165
    for other in (0, 1, 2):
        if other != channel:
            mask &= img[:, :, other] < 95
    return int(mask.sum())


def _frame_at(video: Path, output: Path, seconds: float):
    subprocess.run([
        FFMPEG, "-y", "-hide_banner", "-v", "error", "-ss", str(seconds),
        "-i", str(video), "-frames:v", "1", str(output),
    ], check=True, capture_output=True)
    frame = cv2.imread(str(output))
    assert frame is not None
    return frame


@pytest.mark.skipif(not FFMPEG, reason="FFmpeg unavailable")
def test_mixed_shots_render_padding_then_crop_at_the_actual_cut(tmp_path: Path):
    source = tmp_path / "mixed_shots.mp4"
    output = tmp_path / "mixed_render.mp4"
    subprocess.run([
        FFMPEG, "-y", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "color=c=0x203040:size=1280x720:rate=15:duration=8",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
        "-vf",
        "drawbox=x=120:y=280:w=140:h=140:color=red:t=fill:enable='lt(t,4)',"
        "drawbox=x=1020:y=280:w=140:h=140:color=0x00ff00:t=fill:enable='lt(t,4)',"
        "drawbox=x=580:y=280:w=140:h=140:color=blue:t=fill:enable='gte(t,4)'",
        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(source),
    ], check=True, capture_output=True)

    pad_shot = SimpleNamespace(
        start=0.0, end=4.0, action="pad", targets=[], camera_path=[], winner=None,
    )
    crop_shot = SimpleNamespace(
        start=4.0, end=8.0, action="static_reframe", targets=[],
        camera_path=[(0.0, 0.5, 0.5, 1.0), (4.0, 0.5, 0.5, 1.0)],
        winner=SimpleNamespace(center_x=0.5, center_y=0.5, scale=1.0),
    )
    plan = SimpleNamespace(shots=[pad_shot, crop_shot])
    with patch("modules.video_processor.plan_framing_per_shot", return_value=(plan, {"shot_count": 2})):
        process_clip(
            source, output, 0.0, 8.0, transcript=None, add_captions=False,
            platform="tiktok", reframing_strategy="auto", content_type=None,
        )

    meta = probe_media(output)
    assert (meta["width"], meta["height"]) == (1080, 1920)
    assert meta["has_audio"]
    assert abs(float(meta["duration"]) - 8.0) < 0.2, "video clip boundary/duration drifted"
    ffprobe = find_ffprobe()
    if ffprobe:
        probe = subprocess.run([
            ffprobe, "-v", "error", "-show_entries", "stream=codec_type,duration",
            "-of", "json", str(output),
        ], check=True, capture_output=True, text=True)
        import json
        streams = json.loads(probe.stdout).get("streams", [])
        durations = {s.get("codec_type"): float(s["duration"]) for s in streams if s.get("duration")}
        if "audio" in durations and "video" in durations:
            assert abs(durations["audio"] - durations["video"]) < 0.2, "audio/video stream duration drifted"
    first = _frame_at(output, tmp_path / "first.png", 2.0)
    second = _frame_at(output, tmp_path / "second.png", 6.0)

    # Shot 1 fits the full source in the vertical canvas: both edge subjects
    # are visible together. Shot 2 uses a centered crop: the blue center marker
    # survives, but the opposite-edge subjects no longer appear in the output.
    assert _count_channel(first, 2) > 300, "red subject missing from padded shot"
    assert _count_channel(first, 1) > 300, "green subject missing from padded shot"
    assert _count_channel(second, 0) > 300, "blue subject missing from cropped shot"
    assert _count_channel(second, 2) < 300, "red edge subject should be cropped in shot 2"
    assert _count_channel(second, 1) < 300, "green edge subject should be cropped in shot 2"
