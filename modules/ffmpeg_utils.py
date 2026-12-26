"""FFmpeg discovery, probing, decoding, and transcoding helpers."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def find_ffmpeg() -> str | None:
    candidates: list[str] = []
    for name in ("ffmpeg", "ffmpeg.exe"):
        path = shutil.which(name)
        if path:
            candidates.append(path)

    for env_name in ("FFMPEG_BINARY", "IMAGEIO_FFMPEG_EXE"):
        value = os.getenv(env_name)
        if value:
            candidates.append(value)

    local = os.getenv("LOCALAPPDATA")
    if local:
        root = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if root.exists():
            candidates.extend(str(p) for p in root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"))
            candidates.extend(str(p) for p in root.glob("Gyan.FFmpeg*/*/*/bin/ffmpeg.exe"))

    for env_name in ("ProgramFiles", "ProgramW6432"):
        root = os.getenv(env_name)
        if root:
            candidates.extend([
                str(Path(root) / "ffmpeg" / "bin" / "ffmpeg.exe"),
                str(Path(root) / "FFmpeg" / "bin" / "ffmpeg.exe"),
            ])

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path.resolve())
    return None


def detect_letterbox_bars(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    source_width: int,
    source_height: int,
    *,
    black_threshold: int = 24,
    sample_duration: float = 3.0,
    min_bar_px: int = 6,
    timeout: int = 30,
) -> tuple[int, int, int, int] | None:
    """Detect letterbox/pillarbox (near-black) borders using ffmpeg's own
    ``cropdetect`` filter, rather than reimplementing border-brightness
    analysis in Python -- cropdetect is a mature, well-tested part of
    ffmpeg itself.

    Returns ``(crop_w, crop_h, crop_x, crop_y)`` -- the same order ffmpeg's
    own ``crop=`` filter takes -- for the detected *content* rectangle, or
    ``None`` if no bars worth removing were found (either genuinely none,
    or below ``min_bar_px`` and not worth the extra filter/coordinate
    complexity for a rounding-noise-sized border).

    Samples ``sample_duration`` seconds starting at ``start_time`` (bars
    don't change mid-clip in practice, so scanning the whole clip isn't
    needed); cropdetect's reported crop rectangle converges over several
    frames, so the *last* reported line is used, not the first.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    duration = max(0.5, min(sample_duration, max(0.5, float(end_time) - float(start_time))))
    result = run_command(
        [
            ffmpeg, "-hide_banner", "-ss", f"{start_time:.3f}", "-t", f"{duration:.3f}",
            "-i", str(input_path), "-vf", f"cropdetect=limit={black_threshold}:round=2:reset=1",
            "-f", "null", "-",
        ],
        timeout=timeout,
    )
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", result.stderr or "")
    if not matches:
        return None
    crop_w, crop_h, crop_x, crop_y = (int(v) for v in matches[-1])
    if crop_w <= 0 or crop_h <= 0:
        return None
    crop_w, crop_h = min(crop_w, source_width), min(crop_h, source_height)
    bar_left, bar_right = crop_x, max(0, source_width - crop_w - crop_x)
    bar_top, bar_bottom = crop_y, max(0, source_height - crop_h - crop_y)
    if max(bar_left, bar_right, bar_top, bar_bottom) < min_bar_px:
        return None  # no bars, or too small to be worth cropping
    # cropdetect rounds to even numbers by default (round=2); keep that
    # guarantee explicitly since downstream scale/crop filters assume it.
    crop_w -= crop_w % 2
    crop_h -= crop_h % 2
    return crop_w, crop_h, crop_x, crop_y


def find_ffprobe() -> str | None:
    for name in ("ffprobe", "ffprobe.exe"):
        path = shutil.which(name)
        if path:
            return path
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        candidate = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def ffmpeg_bin_dir() -> str | None:
    ffmpeg = find_ffmpeg()
    return str(Path(ffmpeg).parent) if ffmpeg else None


def run_command(command: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def probe_media(path: str | Path) -> dict[str, Any]:
    """Return primary video metadata using ffprobe."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise RuntimeError("FFprobe was not found. Install FFmpeg and restart PowerShell.")

    file_path = Path(path)
    result = run_command(
        [
            ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(file_path)
        ],
        timeout=45,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"FFprobe could not read media: {detail[-700:]}")

    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError("FFprobe returned invalid JSON metadata.") from exc

    videos = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not videos:
        raise RuntimeError("Media file does not contain a readable video stream.")
    video = videos[0]
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    return {
        "codec": str(video.get("codec_name") or "").lower(),
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "duration": duration,
        "fps": video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1",
        "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
    }


def validate_media_file(path: str | Path, require_audio: bool = False) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists() or file_path.stat().st_size < 1024:
        raise RuntimeError(f"Downloaded video file is missing or suspiciously small: {file_path}")

    meta = probe_media(file_path)
    if meta["width"] <= 0 or meta["height"] <= 0 or meta["duration"] <= 0:
        raise RuntimeError("Downloaded video has invalid dimensions or duration.")
    if require_audio and not meta["has_audio"]:
        raise RuntimeError("Downloaded video has no audio stream.")

    # Validate real decoding, not just container metadata.
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and restart PowerShell.")
    result = run_command(
        [ffmpeg, "-v", "error", "-ss", "0", "-i", str(file_path), "-frames:v", "1", "-f", "null", "-"],
        timeout=60,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"FFmpeg could not decode the first video frame: {detail[-700:]}")
    return meta


def ensure_h264_mp4(path: str | Path) -> str:
    """Normalize a source to broadly compatible H.264/AAC MP4 when needed."""
    source = Path(path)
    meta = validate_media_file(source, require_audio=False)
    if meta["codec"] == "h264" and source.suffix.lower() == ".mp4":
        return str(source)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")

    normalized = source.with_name(source.stem + "_h264.mp4")
    temp = normalized.with_name(normalized.stem + ".tmp.mp4")
    if temp.exists():
        temp.unlink()

    command = [
        ffmpeg, "-y", "-v", "error", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(temp),
    ]
    result = run_command(command, timeout=900)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"FFmpeg could not normalize the source video: {detail[-900:]}")

    validate_media_file(temp, require_audio=meta["has_audio"])
    os.replace(temp, normalized)
    try:
        if normalized.resolve() != source.resolve():
            source.unlink(missing_ok=True)
    except OSError:
        pass
    return str(normalized)
