"""Regression tests for audio-less YouTube source support."""
from pathlib import Path

import pytest

import modules.youtube_handler as youtube_handler


@pytest.mark.parametrize("has_audio", [False, True])
def test_download_preserves_the_source_audio_stream_contract(tmp_path, monkeypatch, has_audio):
    output = tmp_path / "source.mp4"

    class FakeYoutubeDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def download(self, urls):
            assert urls == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
            Path(self.options["outtmpl"]).write_bytes(b"synthetic video payload" * 100)

    monkeypatch.setattr(youtube_handler, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(youtube_handler.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(youtube_handler, "ensure_h264_mp4", lambda path: str(path))

    validation_calls = []

    def fake_validate(path, require_audio=False):
        validation_calls.append(require_audio)
        if require_audio and not has_audio:
            raise RuntimeError("Downloaded video has no audio stream.")
        return {"has_audio": has_audio}

    monkeypatch.setattr(youtube_handler, "validate_media_file", fake_validate)

    result = youtube_handler._download_video_once(
        "https://youtu.be/dQw4w9WgXcQ", output,
    )

    assert result == str(output)
    # First validation accepts a readable video; final validation requires
    # audio only when the original source actually had an audio stream.
    assert validation_calls == [False, has_audio]
