"""Local-video transcript extraction with embedded-caption + Whisper fallback."""
from __future__ import annotations

import json
import re
import subprocess
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from .ffmpeg_utils import find_ffmpeg, find_ffprobe, run_command, validate_media_file


def _parse_timestamp(value: str) -> float:
    value = value.replace(',', '.')
    parts = value.split(':')
    if len(parts) != 3:
        return 0.0
    h, m, s = parts
    return float(h) * 3600.0 + float(m) * 60.0 + float(s)


def _parse_srt(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding='utf-8-sig', errors='ignore')
    blocks = re.split(r'\n\s*\n', raw.strip())
    entries: list[dict[str, Any]] = []
    for block in blocks:
        lines = [line.strip('\ufeff') for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        timing_index = next((i for i, line in enumerate(lines) if '-->' in line), None)
        if timing_index is None:
            continue
        left, right = [part.strip() for part in lines[timing_index].split('-->', 1)]
        try:
            start = _parse_timestamp(left)
            end = _parse_timestamp(right.split()[0])
        except (TypeError, ValueError):
            continue
        text = re.sub(r'<[^>]+>', '', ' '.join(lines[timing_index + 1:]))
        text = re.sub(r'\s+', ' ', text).strip()
        if text and end > start:
            entries.append({
                'text': text,
                'start': round(start, 3),
                'duration': round(end - start, 3),
            })
    return entries


def find_embedded_subtitle_streams(video_path: str | Path) -> list[dict[str, Any]]:
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise RuntimeError('FFprobe was not found. Install FFmpeg and restart PowerShell.')
    result = run_command([
        ffprobe, '-v', 'error', '-select_streams', 's', '-show_streams', '-of', 'json', str(video_path)
    ], timeout=45)
    if result.returncode != 0:
        return []
    try:
        payload = json.loads(result.stdout or '{}')
    except json.JSONDecodeError:
        return []
    streams = []
    for stream in payload.get('streams', []):
        tags = stream.get('tags') or {}
        streams.append({
            'index': int(stream.get('index', -1)),
            'codec_name': str(stream.get('codec_name') or '').lower(),
            'language': tags.get('language') or tags.get('LANGUAGE') or '',
            'title': tags.get('title') or '',
        })
    return streams


def extract_embedded_subtitles(video_path: str | Path, output_dir: str | Path, preferred_languages: tuple[str, ...] = ('en', 'ar')) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    streams = find_embedded_subtitle_streams(video_path)
    if not streams:
        return None

    def rank(stream: dict[str, Any]) -> tuple[int, int]:
        lang = stream.get('language', '').lower()
        lang_rank = preferred_languages.index(lang) if lang in preferred_languages else len(preferred_languages) + 1
        return (lang_rank, stream.get('index', 9999))

    streams.sort(key=rank)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError('FFmpeg was not found. Install FFmpeg and restart PowerShell.')

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob('embedded_subtitles_*.srt'):
        old.unlink(missing_ok=True)

    for stream in streams:
        index = stream['index']
        srt_path = out_dir / f'embedded_subtitles_{index}.srt'
        result = run_command([
            ffmpeg, '-y', '-v', 'error', '-i', str(video_path), '-map', f'0:{index}', '-c:s', 'srt', str(srt_path)
        ], timeout=120)
        if result.returncode != 0 or not srt_path.exists():
            continue
        entries = _parse_srt(srt_path)
        if len(entries) >= 2:
            return entries, stream
    return None


def _estimated_words(text: str, start: float, end: float) -> list[dict[str, Any]]:
    words = text.split()
    if not words:
        return []
    span = max(0.05, end - start)
    step = span / len(words)
    return [
        {'word': word, 'start': round(start + i * step, 3), 'end': round(start + (i + 1) * step, 3)}
        for i, word in enumerate(words)
    ]


def _normalize_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        text = re.sub(r'\s+', ' ', str(entry.get('text', ''))).strip()
        try:
            start = max(0.0, float(entry.get('start', 0.0)))
            duration = max(0.05, float(entry.get('duration', 0.0)))
        except (TypeError, ValueError):
            continue
        end = start + duration
        if not text:
            continue
        words = entry.get('words')
        if not isinstance(words, list) or not words:
            words = _estimated_words(text, start, end)
        normalized.append({'text': text, 'start': round(start, 3), 'duration': round(duration, 3), 'words': words})
    return normalized


@lru_cache(maxsize=2)
def _load_whisper_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def _whisper_backend_preferences() -> list[tuple[str, str]]:
    requested_device = os.getenv("LOCAL_WHISPER_DEVICE", "auto").strip().lower()
    requested_compute = os.getenv("LOCAL_WHISPER_COMPUTE_TYPE", "auto").strip().lower()

    if requested_device not in {"auto", "cpu", "cuda"}:
        requested_device = "auto"

    cuda_available = False
    try:
        import ctranslate2
        cuda_available = "cuda" in ctranslate2.get_supported_compute_types("cuda")
    except Exception:
        try:
            import torch
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    device = "cuda" if requested_device == "auto" and cuda_available else requested_device
    if device == "auto":
        device = "cpu"

    if requested_compute != "auto":
        if device == "cuda":
            return [("cuda", requested_compute), ("cuda", "int8_float16"), ("cuda", "float32"), ("cpu", "int8")]
        return [("cpu", requested_compute), ("cpu", "int8"), ("cpu", "float32")]

    if device == "cuda":
        return [("cuda", "float16"), ("cuda", "int8_float16"), ("cuda", "float32"), ("cpu", "int8")]
    return [("cpu", "int8"), ("cpu", "float32")]


def transcribe_with_whisper(
    video_path: str | Path,
    model_size: str = 'small',
    language: str = 'auto',
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            'Local transcription needs faster-whisper. Run: pip install faster-whisper'
        ) from exc

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError('FFmpeg is required for local transcription. Install FFmpeg and restart PowerShell.')

    last_error: Exception | None = None
    model = None
    device = compute_type = None
    for candidate_device, candidate_compute in _whisper_backend_preferences():
        try:
            model = _load_whisper_model(model_size, candidate_device, candidate_compute)
            device, compute_type = candidate_device, candidate_compute
            break
        except Exception as exc:
            last_error = exc
            continue
    if model is None:
        raise RuntimeError(f'Could not initialize faster-whisper on any supported backend: {last_error}')

    lang = None if language in ('', 'auto', None) else language
    segments, info = model.transcribe(
        str(video_path),
        language=lang,
        beam_size=int(os.getenv("LOCAL_WHISPER_BEAM_SIZE", "5")),
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=True,
    )

    entries: list[dict[str, Any]] = []
    for seg in segments:
        words = []
        for word in getattr(seg, 'words', None) or []:
            start = float(word.start if word.start is not None else seg.start)
            end = float(word.end if word.end is not None else seg.end)
            if end <= start:
                end = start + 0.02
            words.append({
                'word': str(word.word).strip(),
                'start': round(start, 3),
                'end': round(end, 3),
            })
        text = re.sub(r'\s+', ' ', str(seg.text or '')).strip()
        if text:
            entries.append({
                'text': text,
                'start': round(float(seg.start), 3),
                'duration': round(max(0.05, float(seg.end) - float(seg.start)), 3),
                'words': words,
            })

    metadata = {
        'engine': 'faster-whisper',
        'model': model_size,
        'language': getattr(info, 'language', None) or language or 'auto',
        'language_probability': float(getattr(info, 'language_probability', 0.0) or 0.0),
        'device': device,
        'compute_type': compute_type,
    }
    return _normalize_entries(entries), metadata

def get_local_transcript(
    video_path: str | Path,
    cache_dir: str | Path,
    model_size: str = 'small',
    language: str = 'auto',
    preferred_languages: tuple[str, ...] = ('en', 'ar'),
    source_identity: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from hashlib import sha1

    video_path = Path(video_path)
    validate_media_file(video_path, require_audio=True)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    # Use the content-derived source identity when available. Job workspaces are
    # intentionally unique, so keying only by their temporary path/mtime caused
    # Whisper to transcribe the same upload again after a failed Gemini stage.
    cache_source = str(source_identity).strip() if source_identity else (
        f'{video_path.resolve()}:{video_path.stat().st_mtime_ns}'
    )
    signature = sha1(
        f'{cache_source}:{video_path.stat().st_size}:{model_size}:{language}'.encode()
    ).hexdigest()[:16]
    cache_path = cache_root / f'local_transcript_{signature}.json'
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding='utf-8'))
            return payload['transcript'], payload['metadata']
        except Exception:
            cache_path.unlink(missing_ok=True)

    # Word-accurate local ASR is the source of truth for captions. Embedded
    # subtitle tracks are often cue-level only, so using them first forces us
    # to estimate word timings and can produce visibly late/early captions.
    # Fall back to embedded subtitles only when Whisper is unavailable or
    # cannot initialize, while preserving the fallback timing metadata.
    try:
        transcript, metadata = transcribe_with_whisper(video_path, model_size=model_size, language=language)
    except Exception as whisper_exc:
        embedded = extract_embedded_subtitles(video_path, cache_root, preferred_languages=preferred_languages)
        if embedded is None:
            raise whisper_exc
        entries, stream = embedded
        transcript = _normalize_entries(entries)
        metadata = {
            'engine': 'embedded-subtitles-fallback',
            'language': stream.get('language') or 'unknown',
            'stream_index': stream.get('index'),
            'title': stream.get('title') or '',
            'fallback_reason': str(whisper_exc),
        }

    if len(transcript) < 2:
        raise RuntimeError('Could not build a usable transcript from the uploaded video.')

    cache_path.write_text(json.dumps({'transcript': transcript, 'metadata': metadata}, ensure_ascii=False), encoding='utf-8')
    return transcript, metadata
