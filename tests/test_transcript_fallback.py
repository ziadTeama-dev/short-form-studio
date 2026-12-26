from __future__ import annotations
import tempfile
from pathlib import Path
from unittest.mock import patch

import modules.local_transcript as lt


def test_local_transcript_falls_back_to_embedded_subtitles_when_whisper_fails():
    transcript = [{"start": 0.0, "duration": 1.0, "text": "hello world"}, {"start": 1.1, "duration": 0.8, "text": "again friend"}]
    with tempfile.TemporaryDirectory() as td:
        video = Path(td) / "input.mp4"
        video.write_bytes(b"placeholder")
        with patch.object(lt, "validate_media_file", return_value={"duration": 2.0, "has_audio": True}), \
             patch.object(lt, "transcribe_with_whisper", side_effect=RuntimeError("whisper unavailable")), \
             patch.object(lt, "extract_embedded_subtitles", return_value=(transcript, {"language": "en", "index": 2, "title": "English"})):
            got, meta = lt.get_local_transcript(video, Path(td) / "cache")
        assert got[0]["text"] == "hello world"
        assert meta["engine"] == "embedded-subtitles-fallback"


def test_local_transcript_prefers_whisper_when_available():
    transcript = [{"start": 0.0, "duration": 1.0, "text": "hello world", "words": [
        {"word": "hello", "start": 0.0, "end": 0.4},
        {"word": "world", "start": 0.4, "end": 0.9},
    ]}, {"start": 1.1, "duration": 0.8, "text": "again friend", "words": [
        {"word": "again", "start": 1.1, "end": 1.4},
        {"word": "friend", "start": 1.4, "end": 1.8},
    ]}]
    with tempfile.TemporaryDirectory() as td:
        video = Path(td) / "input.mp4"
        video.write_bytes(b"placeholder")
        with patch.object(lt, "validate_media_file", return_value={"duration": 2.0, "has_audio": True}), \
             patch.object(lt, "transcribe_with_whisper", return_value=(transcript, {"engine": "faster-whisper", "model": "small"})), \
             patch.object(lt, "extract_embedded_subtitles") as embedded:
            got, meta = lt.get_local_transcript(video, Path(td) / "cache")
        assert got == transcript
        assert meta["engine"] == "faster-whisper"
        embedded.assert_not_called()


def test_youtube_path_uses_local_transcript_as_canonical_source():
    # The shared pipeline is the sole orchestration path for both Streamlit
    # and CLI. Keep the guard there: analysis and captions must both use the
    # local word-level transcript when it is available.
    from pathlib import Path
    source = Path("modules/pipeline.py").read_text(encoding="utf-8")
    marker = "transcript = local_transcript\n            caption_transcript = local_transcript"
    assert marker in source
