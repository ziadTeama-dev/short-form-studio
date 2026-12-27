"""Optional local speaker diarization and audio/video speaker association.

Speaker IDs are anonymous labels that only exist within one source. This
module never tries to identify a real-world person. Visual association is
conservative and leaves speakers unassigned when mouth-motion evidence is
weak or ambiguous.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

from .ffmpeg_utils import find_ffmpeg

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
_CACHE_VERSION = 1


class SpeakerIntelligenceError(RuntimeError):
    """Raised when the optional local speaker-analysis stage cannot run."""


def normalize_speaker_turns(
    turns: Iterable[dict[str, Any]],
    *,
    duration: float | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize diarization output to source-time intervals."""
    normalized: list[dict[str, Any]] = []
    limit = float(duration) if duration is not None else None
    for item in turns or []:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start", item.get("start_time")))
            end = float(item.get("end", item.get("end_time")))
        except (TypeError, ValueError):
            continue
        speaker_id = str(item.get("speaker_id", item.get("speaker", ""))).strip()
        if not speaker_id or not math.isfinite(start) or not math.isfinite(end):
            continue
        start = max(0.0, start)
        if limit is not None:
            end = min(limit, end)
        if end <= start:
            continue
        normalized.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "speaker_id": speaker_id,
        })
    normalized.sort(key=lambda turn: (turn["start"], turn["end"], turn["speaker_id"]))
    return normalized


def active_speakers_at(
    turns: Iterable[dict[str, Any]],
    timestamp: float,
) -> list[str]:
    """Return every speaker active at timestamp; intervals are half-open."""
    try:
        point = float(timestamp)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(point):
        return []
    active: set[str] = set()
    for turn in turns or []:
        if not isinstance(turn, dict):
            continue
        try:
            start = float(turn.get("start", turn.get("start_time", -1)))
            end = float(turn.get("end", turn.get("end_time", -1)))
        except (TypeError, ValueError):
            continue
        speaker = str(turn.get("speaker_id", turn.get("speaker", ""))).strip()
        if speaker and start <= point < end:
            active.add(speaker)
    return sorted(active)


def map_speakers_to_faces(
    observations: Iterable[dict[str, Any]],
    speaker_turns: Iterable[dict[str, Any]],
    *,
    min_samples: int = 2,
    min_mouth_motion: float = 0.035,
    min_contrast: float = 0.012,
    min_margin: float = 0.015,
) -> dict[tuple[int, str], dict[str, Any]]:
    """Associate anonymous speakers with face tracks using synchronized motion.

    Each observation contains timestamp, track_id, mouth_motion and optional
    shot_id. Assignment is performed independently per shot because a hard cut
    invalidates visual track identity. A match needs repeated mouth activity
    during the speaker's turns and a measurable contrast against that same
    face's motion outside the turns.
    """
    turns = normalize_speaker_turns(speaker_turns)
    rows: list[dict[str, Any]] = []
    for item in observations or []:
        if not isinstance(item, dict):
            continue
        try:
            timestamp = float(item["timestamp"])
            track_id = int(item["track_id"])
            shot_id = int(item.get("shot_id", 0))
            mouth_motion = float(item.get("mouth_motion", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(timestamp) or not math.isfinite(mouth_motion):
            continue
        rows.append({
            "timestamp": timestamp,
            "track_id": track_id,
            "shot_id": shot_id,
            "mouth_motion": max(0.0, min(1.0, mouth_motion)),
            "active": set(active_speakers_at(turns, timestamp)),
        })

    shot_speakers: dict[int, set[str]] = {}
    for row in rows:
        for speaker_id in row["active"]:
            shot_speakers.setdefault(row["shot_id"], set()).add(speaker_id)

    candidates: list[tuple[float, int, str, int, float, int, float]] = []
    for shot_id, speaker_ids in shot_speakers.items():
        shot_rows = [row for row in rows if row["shot_id"] == shot_id]
        track_ids = sorted({row["track_id"] for row in shot_rows})
        for speaker_id in sorted(speaker_ids):
            track_candidates: list[tuple[float, int, float, int, float]] = []
            for track_id in track_ids:
                track_rows = [row for row in shot_rows if row["track_id"] == track_id]
                active_values = [
                    row["mouth_motion"] for row in track_rows
                    if speaker_id in row["active"]
                ]
                if len(active_values) < max(1, int(min_samples)):
                    continue
                inactive_values = [
                    row["mouth_motion"] for row in track_rows
                    if speaker_id not in row["active"]
                ]
                active_mean = sum(active_values) / len(active_values)
                inactive_mean = (
                    sum(inactive_values) / len(inactive_values)
                    if inactive_values else 0.0
                )
                contrast = active_mean - inactive_mean
                if active_mean < float(min_mouth_motion) or contrast < float(min_contrast):
                    continue
                score = active_mean + 0.65 * contrast
                track_candidates.append((
                    score, track_id, active_mean, len(active_values), contrast,
                ))

            track_candidates.sort(reverse=True)
            if not track_candidates:
                continue
            best_score, best_track, active_mean, sample_count, contrast = track_candidates[0]
            second_score = track_candidates[1][0] if len(track_candidates) > 1 else 0.0
            margin = best_score - second_score
            if len(track_candidates) > 1 and margin < float(min_margin):
                continue
            confidence = max(0.0, min(1.0, 0.35 + 1.5 * active_mean + 2.0 * contrast))
            candidates.append((
                best_score, shot_id, speaker_id, best_track,
                active_mean, sample_count, confidence,
            ))

    # One face cannot be assigned to two voices in the same shot. Keep the
    # strongest evidence; weaker/ambiguous speakers remain explicitly unmapped.
    candidates.sort(key=lambda row: (row[0], row[6], row[5]), reverse=True)
    assigned_speakers: set[tuple[int, str]] = set()
    assigned_tracks: set[tuple[int, int]] = set()
    result: dict[tuple[int, str], dict[str, Any]] = {}
    for score, shot_id, speaker_id, track_id, active_mean, sample_count, confidence in candidates:
        speaker_key = (shot_id, speaker_id)
        track_key = (shot_id, track_id)
        if speaker_key in assigned_speakers or track_key in assigned_tracks:
            continue
        assigned_speakers.add(speaker_key)
        assigned_tracks.add(track_key)
        result[speaker_key] = {
            "track_id": track_id,
            "confidence": round(confidence, 3),
            "mean_active_motion": round(active_mean, 4),
            "score": round(score, 4),
            "samples": sample_count,
        }
    return result


def map_turns_through_timeline(
    speaker_turns: Iterable[dict[str, Any]],
    timeline_segments: Iterable[Any],
) -> list[dict[str, Any]]:
    """Map source-time speaker intervals into an edited montage/output timeline."""
    turns = normalize_speaker_turns(speaker_turns)
    mapped: list[dict[str, Any]] = []
    for segment in timeline_segments or []:
        def field(name: str, default: float = 0.0) -> float:
            value = segment.get(name, default) if isinstance(segment, dict) else getattr(segment, name, default)
            return float(value)

        source_start = field("source_start")
        source_end = field("source_end")
        output_start = field("output_start")
        speed = max(1e-6, field("speed", 1.0))
        for turn in turns:
            overlap_start = max(source_start, float(turn["start"]))
            overlap_end = min(source_end, float(turn["end"]))
            if overlap_end - overlap_start < 0.04:
                continue
            mapped.append({
                "start": round(output_start + (overlap_start - source_start) / speed, 3),
                "end": round(output_start + (overlap_end - source_start) / speed, 3),
                "speaker_id": str(turn["speaker_id"]),
            })
    return normalize_speaker_turns(mapped)


def _cache_path(video_path: Path, cache_dir: Path, cache_key: str | None) -> Path:
    stat = video_path.stat()
    identity = (
        f"{cache_key or video_path.name}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"{DIARIZATION_MODEL}|{_CACHE_VERSION}"
    )
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()
    return cache_dir / f"speaker_diarization_{digest}.json"


def diarize_video(
    video_path: str | Path,
    cache_dir: str | Path,
    *,
    cache_key: str | None = None,
    hf_token: str | None = None,
    device: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Community-1 locally once per source version and cache anonymous turns.

    The audio is decoded to a temporary mono 16 kHz WAV. Model inference runs
    locally; Hugging Face is contacted only to access/download the gated model.
    The token is never written to cache or pipeline/project metadata.
    """
    source = Path(video_path).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise SpeakerIntelligenceError("Speaker Intelligence source video is missing or empty.")

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(source, cache_root, cache_key)
    if cache_file.is_file():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if payload.get("version") == _CACHE_VERSION and payload.get("model") == DIARIZATION_MODEL:
                cached_turns = normalize_speaker_turns(payload.get("turns", []))
                return cached_turns, {
                    "model": DIARIZATION_MODEL,
                    "cache_hit": True,
                    "device": payload.get("device", "unknown"),
                    "speaker_count": len({turn["speaker_id"] for turn in cached_turns}),
                    "turn_count": len(cached_turns),
                }
        except Exception:
            cache_file.unlink(missing_ok=True)

    token = str(
        hf_token
        or os.getenv("HF_TOKEN", "")
        or os.getenv("HUGGINGFACE_HUB_TOKEN", "")
    ).strip()
    if not token:
        raise SpeakerIntelligenceError(
            "HF_TOKEN is not set. Accept the Community-1 model conditions on Hugging Face and add HF_TOKEN to your local .env."
        )

    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise SpeakerIntelligenceError(
            "Optional dependency is missing. Install it with pip install -r requirements-speaker-intelligence.txt."
        ) from exc

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise SpeakerIntelligenceError("FFmpeg is required for local speaker diarization.")
    requested_device = str(device or os.getenv("SPEAKER_INTELLIGENCE_DEVICE", "cpu")).strip().lower()
    if requested_device not in {"cpu", "cuda"}:
        requested_device = "cpu"

    try:
        import torch

        with tempfile.TemporaryDirectory(prefix="speaker_intelligence_") as temporary:
            wav_path = Path(temporary) / "source_mono_16k.wav"
            extraction = subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner", "-v", "error", "-i", str(source),
                    "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(wav_path),
                ],
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
            if extraction.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
                detail = (extraction.stderr or extraction.stdout or "unknown FFmpeg error").strip()
                raise SpeakerIntelligenceError(
                    f"Could not extract audio for diarization: {detail[-700:]}"
                )

            pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=token)
            actual_device = "cpu"
            if requested_device == "cuda" and torch.cuda.is_available():
                pipeline.to(torch.device("cuda"))
                actual_device = "cuda"

            output = pipeline(str(wav_path))
            annotation = getattr(output, "speaker_diarization", None)
            if annotation is None:
                annotation = getattr(output, "exclusive_speaker_diarization", None)
            if annotation is None:
                raise SpeakerIntelligenceError(
                    "pyannote returned no speaker diarization annotation."
                )

            raw_turns: list[dict[str, Any]] = []
            if hasattr(annotation, "itertracks"):
                for turn, _track, label in annotation.itertracks(yield_label=True):
                    raw_turns.append({
                        "start": float(turn.start),
                        "end": float(turn.end),
                        "speaker_id": str(label),
                    })
            else:
                for turn, label in annotation:
                    raw_turns.append({
                        "start": float(turn.start),
                        "end": float(turn.end),
                        "speaker_id": str(label),
                    })

        turns = normalize_speaker_turns(raw_turns)
        payload = {
            "version": _CACHE_VERSION,
            "model": DIARIZATION_MODEL,
            "device": actual_device,
            "turns": turns,
        }
        temporary_cache = cache_file.with_suffix(".tmp")
        temporary_cache.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_cache.replace(cache_file)
        return turns, {
            "model": DIARIZATION_MODEL,
            "cache_hit": False,
            "device": actual_device,
            "speaker_count": len({turn["speaker_id"] for turn in turns}),
            "turn_count": len(turns),
        }
    except SpeakerIntelligenceError:
        raise
    except Exception as exc:
        detail = str(exc).replace(token, "[redacted]") if token else str(exc)
        raise SpeakerIntelligenceError(
            f"Local speaker diarization failed: {type(exc).__name__}: {detail[:500]}"
        ) from exc


__all__ = [
    "DIARIZATION_MODEL",
    "SpeakerIntelligenceError",
    "active_speakers_at",
    "diarize_video",
    "map_speakers_to_faces",
    "map_turns_through_timeline",
    "normalize_speaker_turns",
]
