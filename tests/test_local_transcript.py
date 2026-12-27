from pathlib import Path
from unittest.mock import patch

from modules.local_transcript import _parse_srt, _estimated_words, _normalize_entries


def test_parse_srt(tmp_path: Path):
    p = tmp_path / "captions.srt"
    p.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n2\n00:00:03,200 --> 00:00:04,500\nNext line\n",
        encoding="utf-8",
    )
    entries = _parse_srt(p)
    assert len(entries) == 2
    assert entries[0]["start"] == 1.0
    assert entries[0]["duration"] == 2.0


def test_normalize_adds_estimated_words():
    entries = _normalize_entries([{"text": "Hello world", "start": 1, "duration": 2}])
    assert len(entries[0]["words"]) == 2
    assert entries[0]["words"][0]["start"] == 1.0
    assert entries[0]["words"][1]["end"] == 3.0


def test_get_local_transcript_prefers_whisper_over_embedded_subtitles(tmp_path, monkeypatch):
    from modules import local_transcript as lt

    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(lt, "validate_media_file", lambda *args, **kwargs: {"duration": 2.0})
    monkeypatch.setattr(lt, "transcribe_with_whisper", lambda *args, **kwargs: (
        [
            {
                "text": "hello world",
                "start": 0.0,
                "duration": 1.5,
                "words": [
                    {"word": "hello", "start": 0.0, "end": 0.6},
                    {"word": "world", "start": 0.65, "end": 1.5},
                ],
            },
            {"text": "again", "start": 1.55, "duration": 0.25, "words": [{"word": "again", "start": 1.55, "end": 1.8}]},
        ],
        {"engine": "faster-whisper", "model": "small"},
    ))
    monkeypatch.setattr(lt, "extract_embedded_subtitles", lambda *args, **kwargs: (
        [{"text": "embedded wrong", "start": 0.0, "duration": 2.0}],
        {"language": "en", "index": 0, "title": "CC"},
    ))

    transcript, metadata = lt.get_local_transcript(video, tmp_path / "cache")
    assert metadata["engine"] == "faster-whisper"
    assert transcript[0]["words"][1]["start"] == 0.65


def test_get_local_transcript_falls_back_to_embedded_when_whisper_fails(tmp_path, monkeypatch):
    from modules import local_transcript as lt

    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(lt, "validate_media_file", lambda *args, **kwargs: {"duration": 2.0})
    monkeypatch.setattr(lt, "transcribe_with_whisper", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("whisper unavailable")))
    monkeypatch.setattr(lt, "extract_embedded_subtitles", lambda *args, **kwargs: (
        [
            {"text": "fallback words", "start": 0.0, "duration": 1.0},
            {"text": "here", "start": 1.1, "duration": 0.7},
        ],
        {"language": "en", "index": 1, "title": "CC"},
    ))

    transcript, metadata = lt.get_local_transcript(video, tmp_path / "cache")
    assert metadata["engine"] == "embedded-subtitles-fallback"
    assert transcript[0]["words"][0]["start"] == 0.0


def test_transcript_cache_uses_stable_source_identity_across_job_workspaces(tmp_path, monkeypatch):
    from modules import local_transcript as lt

    first_source = tmp_path / "job-one" / "source.mp4"
    second_source = tmp_path / "job-two" / "source.mp4"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    first_source.write_bytes(b"identical video bytes")
    second_source.write_bytes(b"identical video bytes")
    monkeypatch.setattr(lt, "validate_media_file", lambda *args, **kwargs: {"duration": 2.0})

    transcript = [
        {"text": "First sentence.", "start": 0.0, "duration": 1.0, "words": []},
        {"text": "Second sentence.", "start": 1.0, "duration": 1.0, "words": []},
    ]
    with patch(
        "modules.local_transcript.transcribe_with_whisper",
        return_value=(transcript, {"engine": "test"}),
    ) as transcribe:
        first, _ = lt.get_local_transcript(
            first_source, tmp_path / "cache", source_identity="same-content-hash",
        )
        second, _ = lt.get_local_transcript(
            second_source, tmp_path / "cache", source_identity="same-content-hash",
        )

    assert first == second
    transcribe.assert_called_once()
