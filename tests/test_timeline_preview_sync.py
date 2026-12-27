from __future__ import annotations

import sys
import types
from pathlib import Path

from modules.timeline_component import register_streamlit_media_url


def test_media_url_registration_uses_streamlit_manager_and_stable_coordinates(tmp_path, monkeypatch):
    preview = tmp_path / "preview.mp4"
    preview.write_bytes(b"test-video")
    calls = []

    class FakeMediaManager:
        def add(self, data_or_filename, mimetype, coordinates):
            calls.append((data_or_filename, mimetype, coordinates))
            return "/media/fake-preview.mp4"

    class FakeRuntime:
        media_file_mgr = FakeMediaManager()

        @staticmethod
        def exists():
            return True

        @staticmethod
        def get_instance():
            return FakeRuntime()

    fake_streamlit = types.ModuleType("streamlit")
    fake_streamlit.runtime = FakeRuntime
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)

    url = register_streamlit_media_url(preview, coordinates="candidate:1:signature")
    assert url == "/media/fake-preview.mp4"
    assert calls == [(str(preview.resolve()), "video/mp4", "candidate:1:signature")]


def test_media_url_registration_fails_soft_for_missing_file_or_bare_runtime(tmp_path, monkeypatch):
    missing = tmp_path / "missing.mp4"
    assert register_streamlit_media_url(missing, coordinates="missing") is None

    preview = tmp_path / "preview.mp4"
    preview.write_bytes(b"test-video")
    class BareRuntime:
        @staticmethod
        def exists():
            return False

    fake_streamlit = types.ModuleType("streamlit")
    fake_streamlit.runtime = BareRuntime
    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)
    assert register_streamlit_media_url(preview, coordinates="bare") is None


def test_timeline_html_declares_video_preview_and_interaction_labels():
    root = Path(__file__).resolve().parents[1] / "components" / "multitrack_timeline"
    html = (root / "index.html").read_text(encoding="utf-8")
    javascript = (root / "timeline_editor.js").read_text(encoding="utf-8")
    assert 'id="preview-video"' in html
    assert "Synchronized playback preview" in html
    assert "mapOutputTimeToSource" in javascript
    assert "mapSourceTimeToOutput" in javascript
    assert 'addEventListener("timeupdate",updatePlayhead)' in javascript
    assert 'addEventListener("click",seekFromTimeline)' in javascript


def test_candidate_preview_montage_matches_ordered_timeline_duration(tmp_path):
    import json
    import shutil
    import subprocess
    from types import SimpleNamespace

    import pytest

    from modules.pipeline import PipelineOptions, PreparedJob, create_candidate_preview

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg and ffprobe are required for the rendered preview integration test")

    workspace = tmp_path / "preview-workspace"
    workspace.mkdir()
    source = workspace / "source.mp4"
    made = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=12:duration=12",
            "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000:duration=12",
            "-t", "12", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(source),
        ], capture_output=True, text=True, timeout=60,
    )
    assert made.returncode == 0, made.stderr
    before = source.read_bytes()

    prepared = PreparedJob(
        job_id="preview-test", workspace=workspace, actual_video_path=source,
        transcript=[], caption_transcript=[], info={"title": "Synthetic preview"},
        source_id="synthetic", duration=12.0, options=PipelineOptions(),
        shot_boundaries=[0.0, 12.0], segments=[], has_audio=True,
    )
    segment = SimpleNamespace(
        start_time=0.0, end_time=12.0,
        edit_ranges=[{"start": 7.0, "end": 12.0}, {"start": 0.0, "end": 4.0}],
    )
    preview = Path(create_candidate_preview(prepared, 1, segment))
    assert preview.is_file() and preview.stat().st_size > 0
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(preview)],
        capture_output=True, text=True, timeout=20,
    )
    assert probe.returncode == 0, probe.stderr
    duration = float(json.loads(probe.stdout)["format"]["duration"])
    assert duration == pytest.approx(9.0, abs=0.35)
    assert source.read_bytes() == before, "Preview generation must not modify the immutable source video"
