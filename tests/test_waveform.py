from __future__ import annotations

import shutil
import subprocess

import pytest

from modules.waveform import WaveformError, extract_waveform_envelope


def test_waveform_extraction_requires_a_valid_interval_and_source(tmp_path):
    with pytest.raises(WaveformError, match="missing or empty"):
        extract_waveform_envelope(tmp_path / "missing.mp4", 0, 1)
    source = tmp_path / "empty.mp4"
    source.write_bytes(b"")
    with pytest.raises(WaveformError, match="missing or empty"):
        extract_waveform_envelope(source, 0, 1)
    with pytest.raises(WaveformError, match="increasing boundaries"):
        extract_waveform_envelope(source, 2, 1)


def test_waveform_is_bounded_to_a_short_interval():
    # Boundary checks happen before any decoder invocation.
    with pytest.raises(WaveformError, match="limited to 180 seconds"):
        extract_waveform_envelope(__file__, 0, 181)


def test_ffmpeg_waveform_contains_relative_amplitude_and_time_bins(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is unavailable")
    source = tmp_path / "waveform-source.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=12:d=4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
            "-filter:a", "volume='if(between(t,1,2),1,0.08)':eval=frame",
            "-map", "0:v:0", "-map", "1:a:0", "-t", "4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(source),
        ], check=True, capture_output=True, timeout=60,
    )
    rows = extract_waveform_envelope(source, 0.0, 4.0, samples_per_second=8)
    assert 24 <= len(rows) <= 40
    assert all(set(row) == {"source_time", "relative_rms"} for row in rows)
    assert rows[0]["source_time"] == pytest.approx(0.0, abs=0.02)
    assert all(0.0 <= row["relative_rms"] <= 1.0 for row in rows)
    early = [row["relative_rms"] for row in rows if row["source_time"] < 0.8]
    loud = [row["relative_rms"] for row in rows if 1.2 <= row["source_time"] <= 1.8]
    assert loud and early and max(loud) > max(early)
