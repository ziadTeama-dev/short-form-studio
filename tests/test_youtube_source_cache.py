"""Tests for the bounded local YouTube source cache used by analysis retries."""
from pathlib import Path

import modules.pipeline as pipeline


def test_persisted_youtube_source_is_reused_without_redownload(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    source = tmp_path / "workspace" / "source.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"validated synthetic media")

    monkeypatch.setattr(pipeline, "CACHE_DIR", cache_root)
    monkeypatch.setattr(
        pipeline,
        "validate_media_file",
        lambda path, require_audio=False: {"duration": 120.0, "has_audio": True},
    )

    cached = pipeline._persist_youtube_source(
        source,
        video_id="abcdefghijk",
        job_id="job-123",
        expected_duration=120.0,
    )

    assert cached == cache_root / "youtube_sources" / "abcdefghijk.mp4"
    assert cached.is_file()
    assert cached.read_bytes() == source.read_bytes()

    reused = pipeline._find_cached_youtube_source("abcdefghijk", 120.0)
    assert reused == cached


def test_youtube_source_cache_rejects_wrong_duration(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cached = cache_root / "youtube_sources" / "abcdefghijk.mp4"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"stale media")

    monkeypatch.setattr(pipeline, "CACHE_DIR", cache_root)
    monkeypatch.setattr(
        pipeline,
        "validate_media_file",
        lambda path, require_audio=False: {"duration": 85.0, "has_audio": True},
    )

    assert pipeline._find_cached_youtube_source("abcdefghijk", 120.0) is None
    assert not cached.exists()


def test_youtube_source_cache_expires_old_entries(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cached = cache_root / "youtube_sources" / "abcdefghijk.mp4"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"old media")

    monkeypatch.setattr(pipeline, "CACHE_DIR", cache_root)
    monkeypatch.setattr(pipeline, "YOUTUBE_SOURCE_CACHE_TTL_SECONDS", 0)

    assert pipeline._find_cached_youtube_source("abcdefghijk", 120.0) is None
    assert not cached.exists()


def test_source_cache_write_failure_keeps_current_job_source(tmp_path, monkeypatch):
    source = tmp_path / "workspace" / "source.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"still usable for this job")

    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path / "cache")

    def fail_copy(*_args, **_kwargs):
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(pipeline.shutil, "copy2", fail_copy)

    result = pipeline._persist_youtube_source(
        source,
        video_id="abcdefghijk",
        job_id="job-123",
        expected_duration=120.0,
    )

    assert result == source
    assert source.is_file()
