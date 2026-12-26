"""Small utilities used by the Streamlit UI and pipeline."""
from __future__ import annotations

import html
import os
import shutil
from pathlib import Path


def cleanup_temp_files(directory: str | Path, preserve: tuple[str, ...] = ()) -> None:
    directory = Path(directory)
    if not directory.exists():
        return
    preserve_set = set(preserve)
    for item in directory.iterdir():
        if item.name in preserve_set:
            continue
        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
            else:
                shutil.rmtree(item)
        except OSError:
            pass


def format_duration(seconds: float | int) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_score_color(score: int) -> str:
    if score >= 90:
        return "#00C853"
    if score >= 75:
        return "#64DD17"
    if score >= 60:
        return "#FFD600"
    if score >= 45:
        return "#FF9100"
    return "#FF1744"


def get_score_emoji(score: int) -> str:
    if score >= 90:
        return "🔥"
    if score >= 75:
        return "⚡"
    if score >= 60:
        return "👍"
    if score >= 45:
        return "😐"
    return "💤"


def safe_html(value: str) -> str:
    return html.escape(str(value), quote=True)


def make_output_filename(
    index: int, video_id: str, platform: str = "tiktok", job_id: str | None = None,
) -> str:
    safe_platform = "".join(ch for ch in str(platform).lower() if ch.isalnum() or ch in ("-", "_")) or "platform"
    safe_video_id = "".join(ch for ch in str(video_id) if ch.isalnum() or ch in ("-", "_")) or "source"
    suffix = ""
    if job_id:
        # A per-job suffix prevents concurrent reruns for the same source from
        # overwriting a clip, subtitle, or cover that another session owns.
        safe_job_id = "".join(ch for ch in str(job_id) if ch.isalnum() or ch in ("-", "_"))
        suffix = f"_{safe_job_id[:12]}" if safe_job_id else ""
    return f"clip_{index:02d}_{safe_platform}_{safe_video_id}{suffix}.mp4"
