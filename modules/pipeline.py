"""Headless clip-generation pipeline.

The v27 app baked its entire pipeline (download → transcript → shot
detection → AI analysis → render) directly into the Streamlit script, which
meant the only way to run it was clicking through the UI once per video —
no batch processing, no server/cron automation, nothing scriptable. That's
a hard ceiling on "clip any kind of content at scale."

This module is the same pipeline, extracted so it can be driven headlessly:
``cli.py`` uses it directly for batch/automated runs. It calls the exact
same lower-level modules (``video_processor.process_clip``,
``gemini_analyzer.analyze_transcript``, etc.) that power the Streamlit app,
so behavior stays consistent between the UI and automation paths.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from config import (
    ANALYSIS_FRAME_COUNT,
    CACHE_DIR,
    CAPTIONS_ENABLED_BY_DEFAULT,
    DEFAULT_GEMINI_MODEL,
    EXPORT_SUBTITLES_BY_DEFAULT,
    EXPORT_THUMBNAIL_BY_DEFAULT,
    LOCAL_TRANSCRIPT_LANGUAGE,
    LOCAL_WHISPER_MODEL,
    MAX_CLIPS_TO_GENERATE,
    MAX_VIDEO_DURATION,
    MAX_UPLOAD_SIZE_MB,
    MIN_CLIP_DURATION,
    MAX_CLIP_DURATION,
    NORMALIZE_LOUDNESS_BY_DEFAULT,
    OUTPUT_DIR,
    RENDER_CONCURRENCY,
    SHOT_DETECTION_THRESHOLD,
    SHOT_DETECTION_TIMEOUT,
    SHOT_MIN_DURATION,
    TEMP_DIR,
    TIGHTEN_PACING_BY_DEFAULT,
    CLEAN_AUDIO_BY_DEFAULT,
)
from modules.analytics import append_clip_record, default_ledger_path
from modules.audio_events import analyze_audio_events
from modules.visual_events import analyze_visual_motion_events
from modules.captions import resolve_caption_selection
from modules.ffmpeg_utils import ensure_h264_mp4, find_ffmpeg, run_command, validate_media_file
from modules.gemini_analyzer import _analysis_cache_fingerprint, analyze_transcript
from modules.local_transcript import get_local_transcript
from modules.observability import StageTimer, log_event, new_job_id
from modules.platforms import get_platform_profile
from modules.quality_control import validate_rendered_clip
from modules.shot_detector import build_shot_boundaries, detect_scene_cuts
from modules.subtitles import write_sidecar_captions
from modules.thumbnail import extract_cover_frame
from modules.utils import cleanup_temp_files, make_output_filename
from modules.video_processor import ProcessClipResult, process_clip, sample_frames
from modules.timeline_editor import compose_edit_timelines, create_timeline_montage
from modules.workspace import create_workspace, remove_workspace

ProgressCallback = Callable[[int, str], None]


def _noop_progress(_pct: int, _message: str) -> None:
    return None


def _copy_video_and_hash(source: Path, destination: Path) -> str:
    """Copy a validated-size input into this job's private workspace and hash it."""
    digest = hashlib.sha1()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        while True:
            block = src.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            dst.write(block)
    return digest.hexdigest()[:12]


YOUTUBE_SOURCE_CACHE_TTL_SECONDS = 14 * 24 * 60 * 60
YOUTUBE_SOURCE_CACHE_MAX_BYTES = 8 * 1024 * 1024 * 1024


def _youtube_source_cache_dir() -> Path:
    return Path(CACHE_DIR) / "youtube_sources"


def _prune_youtube_source_cache(directory: Path, *, protected: Path | None = None) -> None:
    """Keep the YouTube source cache bounded and remove old unused files."""
    try:
        files = [item for item in directory.glob("*.mp4") if item.is_file()]
        now = time.time()
        for item in files:
            if protected is not None and item.resolve() == protected.resolve():
                continue
            try:
                if now - item.stat().st_mtime > YOUTUBE_SOURCE_CACHE_TTL_SECONDS:
                    item.unlink(missing_ok=True)
            except OSError:
                continue

        files = sorted(
            (item for item in directory.glob("*.mp4") if item.is_file()),
            key=lambda item: item.stat().st_mtime,
        )
        total_bytes = sum(item.stat().st_size for item in files)
        for item in files:
            if total_bytes <= YOUTUBE_SOURCE_CACHE_MAX_BYTES:
                break
            if protected is not None and item.resolve() == protected.resolve():
                continue
            try:
                size = item.stat().st_size
                item.unlink(missing_ok=True)
                total_bytes -= size
            except OSError:
                continue
    except OSError as exc:
        log_event("youtube_source_cache_prune_failed", error=str(exc)[:300])


def _find_cached_youtube_source(video_id: str, expected_duration: float) -> Path | None:
    """Return a validated, recent source file so failed AI requests do not redownload it."""
    directory = _youtube_source_cache_dir()
    cached_path = directory / f"{video_id}.mp4"
    if not cached_path.is_file():
        return None
    try:
        age = time.time() - cached_path.stat().st_mtime
        if age > YOUTUBE_SOURCE_CACHE_TTL_SECONDS:
            cached_path.unlink(missing_ok=True)
            return None
        metadata = validate_media_file(cached_path, require_audio=False)
        cached_duration = float(metadata.get("duration", 0.0) or 0.0)
        tolerance = max(2.5, float(expected_duration) * 0.005)
        if cached_duration <= 0 or abs(cached_duration - float(expected_duration)) > tolerance:
            cached_path.unlink(missing_ok=True)
            log_event(
                "youtube_source_cache_invalidated",
                video_id=video_id,
                expected_duration=round(float(expected_duration), 3),
                cached_duration=round(cached_duration, 3),
            )
            return None
        # Refresh LRU age and keep this active source protected while pruning.
        cached_path.touch()
        _prune_youtube_source_cache(directory, protected=cached_path)
        log_event(
            "youtube_source_cache_hit",
            video_id=video_id,
            size_bytes=cached_path.stat().st_size,
        )
        return cached_path
    except Exception as exc:
        cached_path.unlink(missing_ok=True)
        log_event("youtube_source_cache_invalidated", video_id=video_id, error=str(exc)[:300])
        return None


def _copy_cached_youtube_source(cached_path: Path, workspace: Path, video_id: str) -> Path:
    """Copy a shared cache entry into this job's private workspace.

    Cache pruning is global and can run concurrently for another video. Jobs
    must never read/render directly from a cache file that another job may evict.
    """
    source = Path(cached_path)
    destination = Path(workspace) / "source" / f"source_{video_id}.mp4"
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_size = source.stat().st_size
    shutil.copy2(source, destination)
    if not destination.is_file() or destination.stat().st_size != expected_size:
        destination.unlink(missing_ok=True)
        raise OSError("Cached YouTube source copy was incomplete.")
    return destination


def _persist_youtube_source(
    source_path: Path,
    video_id: str,
    job_id: str,
    expected_duration: float,
) -> Path:
    """Atomically cache a successfully downloaded source; fail soft if storage is unavailable."""
    directory = _youtube_source_cache_dir()
    target = directory / f"{video_id}.mp4"
    temporary = directory / f".{video_id}.{job_id}.tmp.mp4"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if not source_path.is_file():
            return source_path
        shutil.copy2(source_path, temporary)
        metadata = validate_media_file(temporary, require_audio=False)
        cached_duration = float(metadata.get("duration", 0.0) or 0.0)
        tolerance = max(2.5, float(expected_duration) * 0.005)
        if cached_duration <= 0 or abs(cached_duration - float(expected_duration)) > tolerance:
            raise RuntimeError("Downloaded source duration did not match YouTube metadata.")
        temporary.replace(target)
        target.touch()
        _prune_youtube_source_cache(directory, protected=target)
        log_event(
            "youtube_source_cache_saved",
            video_id=video_id,
            size_bytes=target.stat().st_size,
        )
        return target
    except Exception as exc:
        log_event("youtube_source_cache_write_failed", video_id=video_id, error=str(exc)[:300])
        return source_path
    finally:
        temporary.unlink(missing_ok=True)


def _cached_scene_cuts(
    actual_video_path: Path,
    source_id: str,
    duration: float,
) -> list[float]:
    """Reuse completed shot detection across retries of the same source."""
    if not actual_video_path.is_file():
        return detect_scene_cuts(
            actual_video_path,
            threshold=SHOT_DETECTION_THRESHOLD,
            min_shot_duration=SHOT_MIN_DURATION,
            timeout=SHOT_DETECTION_TIMEOUT,
        )
    try:
        size_bytes = actual_video_path.stat().st_size
    except OSError:
        size_bytes = 0
    identity = (
        f"{source_id}:{size_bytes}:{round(float(duration), 3)}:"
        f"{SHOT_DETECTION_THRESHOLD}:{SHOT_MIN_DURATION}:scene-cuts-v1"
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    cache_path = Path(CACHE_DIR) / "shot_boundaries" / f"{digest}.json"
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cuts = [float(value) for value in payload["cuts"]]
            if all(0.0 <= value <= float(duration) for value in cuts):
                log_event("scene_cut_cache_hit", source_id=source_id, cut_count=len(cuts))
                return cuts
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            cache_path.unlink(missing_ok=True)

    cuts = detect_scene_cuts(
        actual_video_path,
        threshold=SHOT_DETECTION_THRESHOLD,
        min_shot_duration=SHOT_MIN_DURATION,
        timeout=SHOT_DETECTION_TIMEOUT,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(f"{cache_path.stem}.tmp")
    try:
        temporary.write_text(json.dumps({"cuts": cuts}), encoding="utf-8")
        temporary.replace(cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    log_event("scene_cut_cache_saved", source_id=source_id, cut_count=len(cuts))
    return cuts


@dataclass
class PipelineOptions:
    platform: str = "tiktok"
    max_clips: int = 6
    model_name: str = DEFAULT_GEMINI_MODEL
    add_captions: bool = CAPTIONS_ENABLED_BY_DEFAULT
    caption_preset: str = "auto"
    caption_theme: str | None = None
    caption_layout: str = "auto"
    caption_language: str = "auto"
    caption_debug: bool = False
    reframing_override: str = "auto"
    normalize_loudness: bool = NORMALIZE_LOUDNESS_BY_DEFAULT
    tighten_pacing: bool = TIGHTEN_PACING_BY_DEFAULT
    clean_audio: bool = CLEAN_AUDIO_BY_DEFAULT
    audio_event_analysis_enabled: bool = True
    agentic_video_enabled: bool = False
    visual_motion_analysis_enabled: bool = False
    export_subtitles: bool = EXPORT_SUBTITLES_BY_DEFAULT
    export_thumbnail: bool = EXPORT_THUMBNAIL_BY_DEFAULT
    concurrency: int = RENDER_CONCURRENCY
    write_analytics: bool = True
    # Upload-source-only:
    local_language: str = "auto"
    source_has_burned_captions: bool = False
    title: str = ""
    # Optional editorial preferences. Kept as plain JSON-compatible values so
    # Streamlit and CLI share the same backward-compatible pipeline interface.
    creator_brief: dict[str, Any] = field(default_factory=dict)
    speaker_intelligence_enabled: bool = False


@dataclass
class ClipResult:
    segment: Any
    path: str
    media_meta: dict[str, Any]
    srt_path: str | None = None
    vtt_path: str | None = None
    thumbnail_path: str | None = None
    edit_timeline_path: str | None = None
    jump_cuts_applied: bool = False
    seconds_removed_by_pacing: float = 0.0


@dataclass
class PipelineResult:
    job_id: str
    info: dict[str, Any]
    source_id: str
    platform: str
    clips: list[ClipResult] = field(default_factory=list)
    render_failures: list[str] = field(default_factory=list)
    shot_boundaries: list[float] = field(default_factory=list)
    speaker_intelligence: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedJob:
    """Analysis-complete job waiting for the user to approve clip boundaries."""
    job_id: str
    workspace: Path
    actual_video_path: Path
    transcript: list[dict[str, Any]]
    caption_transcript: list[dict[str, Any]] | None
    info: dict[str, Any]
    source_id: str
    duration: float
    options: PipelineOptions
    shot_boundaries: list[float]
    segments: list[Any]
    has_audio: bool = True
    _consumed: bool = False
    project_id: str | None = None


class PipelineError(RuntimeError):
    pass


def _youtube_function(name: str, *args: Any, **kwargs: Any) -> Any:
    """Load optional network/download dependencies only when YouTube is used."""
    try:
        from modules import youtube_handler
    except ImportError as exc:
        missing = getattr(exc, "name", None) or str(exc)
        raise PipelineError(
            f"YouTube support dependencies are unavailable ({missing}). Install declared dependencies with `pip install -r requirements.txt`."
        ) from exc
    return getattr(youtube_handler, name)(*args, **kwargs)


# Keep these module-level names available so tests and alternative frontends
# can inject/replace the downloader without importing third-party SDKs early.
def extract_video_id(url: str) -> str | None:
    return _youtube_function("extract_video_id", url)


def get_video_info(url: str) -> dict[str, Any]:
    return _youtube_function("get_video_info", url)


def get_transcript(video_id: str) -> list[dict[str, Any]]:
    return _youtube_function("get_transcript", video_id)


def download_video(url: str, output_path: str | Path) -> str:
    return _youtube_function("download_video", url, output_path)


def _resolve_caption_inputs(options: PipelineOptions) -> tuple[str | None, str | None]:
    theme = options.caption_theme
    layout = None if options.caption_layout in (None, "auto") else options.caption_layout
    return theme, layout


def _render_one_clip(
    *,
    job_id: str,
    idx: int,
    segment: Any,
    actual_video_path: Path,
    transcript_for_render: list[dict[str, Any]] | None,
    shot_boundaries: list[float],
    source_id: str,
    options: PipelineOptions,
    platform_profile,
    speaker_turns: list[dict[str, Any]] | None = None,
    source_has_audio: bool = True,
    source_duration: float | None = None,
) -> ClipResult:
    timer = StageTimer(job_id, f"render_clip_{idx}")
    filename = make_output_filename(idx, source_id, options.platform, job_id=job_id)
    output_path = OUTPUT_DIR / filename
    theme, layout = _resolve_caption_inputs(options)
    resolved_preset, resolved_layout = resolve_caption_selection(
        options.caption_preset,
        layout,
        ai_preset=getattr(segment, "caption_preset", None),
        ai_layout=getattr(segment, "caption_layout", None),
    )
    add_captions = options.add_captions and not options.source_has_burned_captions
    # Transcript edits are per approved candidate. The original job transcript
    # stays immutable and remains the default for every other candidate.
    clip_transcript = getattr(segment, "transcript_override", None) or transcript_for_render
    edit_ranges = getattr(segment, "edit_ranges", None) or []
    render_source_path = actual_video_path
    render_start = float(segment.start_time)
    render_end = float(segment.end_time)
    render_transcript = clip_transcript
    render_shots = list(shot_boundaries)
    render_speaker_turns = list(speaker_turns or [])
    source_to_montage = None
    temporary = TemporaryDirectory(prefix="shortform_timeline_", dir=str(TEMP_DIR)) if edit_ranges else None
    try:
        if edit_ranges:
            montage_path = Path(temporary.name) / "timeline_montage.mp4"
            render_source_path, source_to_montage = create_timeline_montage(
                find_ffmpeg(), actual_video_path, montage_path, edit_ranges,
                source_duration=float(source_duration or getattr(segment, "source_duration", 0) or segment.end_time),
                clip_start=float(segment.start_time), clip_end=float(segment.end_time),
                has_audio=source_has_audio,
            )
            render_start, render_end = 0.0, source_to_montage.output_duration
            render_transcript = source_to_montage.map_transcript(clip_transcript)
            if render_speaker_turns:
                from modules.speaker_intelligence import map_turns_through_timeline
                render_speaker_turns = map_turns_through_timeline(
                    render_speaker_turns, source_to_montage.segments,
                )
            mapped_shots = [
                mapped for boundary in shot_boundaries
                if (mapped := source_to_montage.map_source_time(float(boundary))) is not None
            ]
            piece_boundaries = [float(piece.output_start) for piece in source_to_montage.segments[1:]]
            render_shots = sorted({round(float(value), 4) for value in [*mapped_shots, *piece_boundaries] if render_start < float(value) < render_end})

        result = process_clip(
            render_source_path,
            output_path,
            render_start,
            render_end,
            transcript=render_transcript,
            add_captions=add_captions,
            caption_style=resolved_preset,
            caption_preset=resolved_preset,
            caption_theme=theme,
            caption_layout=resolved_layout,
            caption_language=options.caption_language,
            caption_debug=options.caption_debug,
            platform=options.platform,
            # Preserve AUTO all the way into process_clip; Gemini's preference is
            # a soft hint consumed by the per-shot planner, not a legacy override.
            reframing_strategy=(options.reframing_override or "auto"),
            reframing_hint=getattr(segment, "reframing_strategy", None),
            shot_boundaries=render_shots,
            speaker_turns=render_speaker_turns,
            content_type=getattr(segment, "content_type", None),
            normalize_loudness=options.normalize_loudness,
            tighten_pacing=options.tighten_pacing,
            clean_audio=options.clean_audio,
            return_details=True,
        )
        assert isinstance(result, ProcessClipResult)
        final_edit_timeline = result.edit_timeline
        if source_to_montage is not None and final_edit_timeline is not None:
            # ProcessClipResult is immutable; keep the composed canonical EDL
            # separate from the processor's intermediate montage-relative EDL.
            final_edit_timeline = compose_edit_timelines(source_to_montage, final_edit_timeline)
    finally:
        if temporary is not None:
            temporary.cleanup()

    media_meta = validate_rendered_clip(
        output_path,
        min_duration=8.0,
        max_duration=90.0,
        expected_width=platform_profile.width,
        expected_height=platform_profile.height,
        require_audio=source_has_audio,
    )

    clip = ClipResult(
        segment=segment,
        path=str(output_path),
        media_meta=media_meta,
        jump_cuts_applied=result.jump_cuts_applied,
        seconds_removed_by_pacing=result.seconds_removed_by_pacing,
    )

    # Save the canonical edit mapping next to the export so source/output time
    # relationships can be audited and reused by downstream tooling.
    if final_edit_timeline is not None:
        try:
            clip.edit_timeline_path = final_edit_timeline.save(output_path.with_suffix(".edl.json"))
        except Exception as exc:
            log_event("edit_timeline_export_failed", job_id=job_id, clip_index=idx, error=str(exc))

    # Bonus artifacts are best-effort: a failure here should never fail an
    # otherwise-successful render.
    if options.export_subtitles:
        try:
            if final_edit_timeline is not None:
                # Sidecars use the final output timeline, not source timestamps;
                # this is essential when silence removal creates internal cuts.
                sidecar_transcript = final_edit_timeline.map_transcript(clip_transcript)
                written = write_sidecar_captions(
                    sidecar_transcript, 0.0, final_edit_timeline.output_duration, output_path,
                )
            else:
                # Backward-compatible path for injected/older processors which
                # do not yet provide an EDL.
                written = write_sidecar_captions(
                    clip_transcript, result.start_time, result.end_time, output_path,
                )
            clip.srt_path = written.get("srt")
            clip.vtt_path = written.get("vtt")
        except Exception as exc:
            log_event("sidecar_captions_failed", job_id=job_id, clip_index=idx, error=str(exc))

    if options.export_thumbnail:
        try:
            thumb_path = output_path.with_suffix(".cover.jpg")
            if final_edit_timeline and final_edit_timeline.metadata.get("manual_timeline_edit"):
                # Cover frames come from the source interval that opens the final
                # output, not from montage-relative timestamps.
                cover_start = final_edit_timeline.segments[0].source_start
                cover_end = final_edit_timeline.segments[0].source_end
            else:
                cover_start, cover_end = result.start_time, result.end_time
            clip.thumbnail_path = extract_cover_frame(
                actual_video_path, cover_start, cover_end, thumb_path,
            )
        except Exception as exc:
            log_event("thumbnail_failed", job_id=job_id, clip_index=idx, error=str(exc))

    if options.write_analytics:
        try:
            brief_fingerprint = hashlib.sha256(
                json.dumps(options.creator_brief or {}, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
            ).hexdigest()[:16]
            qc = media_meta.get("qc", {}) if isinstance(media_meta.get("qc", {}), dict) else {}
            append_clip_record(default_ledger_path(OUTPUT_DIR), {
                "job_id": job_id,
                "source_id": source_id,
                "clip_id": Path(clip.path).stem,
                "output_filename": Path(clip.path).name,
                "source_start_seconds": float(segment.start_time),
                "source_end_seconds": float(segment.end_time),
                "source_edit_ranges": getattr(segment, "edit_ranges", []) or [],
                "platform": options.platform,
                "model_name": options.model_name,
                "analysis_prompt_fingerprint": _analysis_cache_fingerprint(),
                "creator_brief_fingerprint": brief_fingerprint,
                "language_preference": (options.creator_brief or {}).get("language_preference", "auto"),
                "virality_score": getattr(segment, "virality_score", None),
                "hook_score": getattr(segment, "hook_score", None),
                "story_completeness_score": getattr(segment, "story_completeness_score", None),
                "story_complete_estimate": getattr(segment, "story_complete", None),
                "story_integrity_decision": getattr(segment, "story_integrity_decision", "REVIEW"),
                "story_integrity_issues": getattr(segment, "story_integrity_issues", []),
                "boundary_repair_actions": getattr(segment, "boundary_repair_actions", []),
                "original_start_seconds": getattr(segment, "original_start_time", None),
                "original_end_seconds": getattr(segment, "original_end_time", None),
                "hook_type": getattr(segment, "hook_type", "unknown"),
                "editorial_reason": getattr(segment, "reason", None),
                "topics": getattr(segment, "topics", []),
                "content_type": getattr(segment, "content_type", None),
                "reframing_strategy": getattr(segment, "reframing_strategy", None),
                "caption_preset": resolved_preset,
                "duration": media_meta.get("duration"),
                "jump_cuts_applied": clip.jump_cuts_applied,
                "seconds_removed_by_pacing": clip.seconds_removed_by_pacing,
                "title": getattr(segment, "title", None),
                "qc_status": qc.get("status", "unavailable"),
                "qc_warnings": qc.get("warnings", []),
            })
        except Exception as exc:
            log_event("analytics_write_failed", job_id=job_id, clip_index=idx, error=str(exc))

    timer.finish(success=True, clip_duration_s=media_meta["duration"], codec=media_meta["codec"])
    return clip


def _render_all(
    *,
    job_id: str,
    segments: list[Any],
    actual_video_path: Path,
    transcript_for_render: list[dict[str, Any]] | None,
    shot_boundaries: list[float],
    source_id: str,
    options: PipelineOptions,
    on_progress: ProgressCallback,
    speaker_turns: list[dict[str, Any]] | None = None,
    source_has_audio: bool = True,
    source_duration: float | None = None,
) -> tuple[list[ClipResult], list[str]]:
    platform_profile = get_platform_profile(options.platform)
    clips: list[ClipResult] = []
    failures: list[str] = []
    total = max(1, len(segments))
    done = 0

    def render(idx_segment: tuple[int, Any]) -> tuple[int, ClipResult | None, str | None]:
        idx, segment = idx_segment
        output_path = OUTPUT_DIR / make_output_filename(idx, source_id, options.platform, job_id=job_id)
        try:
            clip = _render_one_clip(
                job_id=job_id, idx=idx, segment=segment, actual_video_path=actual_video_path,
                transcript_for_render=transcript_for_render, shot_boundaries=shot_boundaries,
                source_id=source_id, options=options, platform_profile=platform_profile,
                speaker_turns=speaker_turns,
                source_has_audio=source_has_audio, source_duration=source_duration,
            )
            return idx, clip, None
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            log_event("clip_rejected", job_id=job_id, clip_index=idx, error=str(exc))
            return idx, None, f"Clip #{idx}: {exc}"

    indexed = list(enumerate(segments, start=1))
    workers = max(1, min(options.concurrency, len(indexed)))
    if workers <= 1:
        for pair in indexed:
            idx, clip, failure = render(pair)
            if clip:
                clips.append(clip)
            if failure:
                failures.append(failure)
            done += 1
            on_progress(68 + int(done / total * 32), f"Rendered {done}/{total}")
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(render, pair): pair[0] for pair in indexed}
            for future in as_completed(futures):
                idx, clip, failure = future.result()
                if clip:
                    clips.append(clip)
                if failure:
                    failures.append(failure)
                done += 1
                on_progress(68 + int(done / total * 32), f"Rendered {done}/{total}")
        clips.sort(key=lambda c: c.path)  # deterministic order regardless of completion order

    return clips, failures


def _analyze_candidates(
    *,
    workspace: Path,
    actual_video_path: Path,
    transcript: list[dict[str, Any]],
    info: dict[str, Any],
    source_id: str,
    duration: float,
    api_key: str,
    options: PipelineOptions,
    on_progress: ProgressCallback,
    source_has_audio: bool = True,
    audio_event_analysis_enabled: bool | None = None,
) -> tuple[list[Any], list[float]]:
    """Shared analysis stage used by Streamlit review and the headless CLI."""
    platform_profile = get_platform_profile(options.platform)
    on_progress(45, "Detecting scene / shot boundaries…")
    cuts = _cached_scene_cuts(actual_video_path, source_id, duration)
    shot_boundaries = build_shot_boundaries(cuts, duration)
    on_progress(48, f"Detected {max(1, len(shot_boundaries) - 1)} shots")

    audio_events: list[dict[str, Any]] = []
    enabled = options.audio_event_analysis_enabled if audio_event_analysis_enabled is None else bool(audio_event_analysis_enabled)
    if enabled and source_has_audio:
        on_progress(49, "Checking timestamped audio-energy changes (local heuristic; no semantic labels)…")
        try:
            try:
                source_size = actual_video_path.stat().st_size
            except OSError:
                source_size = 0
            cache_identity = f"{source_id}_{source_size}_{int(round(duration * 1000))}"
            audio_cache_path = Path(CACHE_DIR) / "audio_events" / f"{cache_identity}_audio-events-v1.json"
            audio_events = analyze_audio_events(actual_video_path, cache_path=audio_cache_path)
            log_event(
                "audio_event_analysis_complete", source_id=source_id,
                event_count=len(audio_events), detector="rms_window_heuristic_v1",
            )
        except Exception as exc:
            # The detector is optional and must never prevent the source from
            # proceeding through the existing transcript/visual analysis.
            log_event("audio_event_analysis_skipped", source_id=source_id, error=str(exc)[:240])
            audio_events = []

    visual_events: list[dict[str, Any]] = []
    if options.visual_motion_analysis_enabled:
        on_progress(50, "Measuring sparse optical-flow changes (experimental visual heuristic)…")
        try:
            try:
                source_size = actual_video_path.stat().st_size
            except OSError:
                source_size = 0
            cache_identity = f"{source_id}_{source_size}_{int(round(duration * 1000))}"
            visual_cache_path = Path(CACHE_DIR) / "visual_events" / f"{cache_identity}_visual-motion-v1.json"
            visual_events = analyze_visual_motion_events(actual_video_path, cache_path=visual_cache_path)
            log_event(
                "visual_motion_analysis_complete", source_id=source_id,
                event_count=len(visual_events), detector="sparse_optical_flow_v1",
            )
        except Exception as exc:
            # Experimental visual motion is optional; never block regular discovery.
            log_event("visual_motion_analysis_skipped", source_id=source_id, error=str(exc)[:240])
            visual_events = []

    frames_dir = workspace / "analysis" / "frames"
    try:
        frame_paths = sample_frames(actual_video_path, frames_dir, ANALYSIS_FRAME_COUNT)
        on_progress(52, f"Sampled {len(frame_paths)} global overview frames")
    except Exception as exc:
        # Global frames improve coarse context but are optional. Transcript-led
        # selection should still work if a codec/FFmpeg frame extraction fails.
        frame_paths = []
        log_event("analysis_overview_frames_unavailable", error=str(exc)[:500])
        on_progress(52, "Overview frames unavailable; continuing with transcript and shot evidence…")

    def analysis_progress(message: str, fraction: float) -> None:
        on_progress(52 + int(max(0.0, min(1.0, fraction)) * 16), message)

    requested_max_clips = max(1, min(MAX_CLIPS_TO_GENERATE, int(options.max_clips)))
    segments = analyze_transcript(
        transcript_data=transcript,
        video_title=info["title"],
        video_duration=duration,
        api_key=api_key,
        model_name=options.model_name,
        platform=options.platform,
        frame_paths=frame_paths,
        cache_dir=CACHE_DIR,
        video_id=source_id,
        progress_callback=analysis_progress,
        shot_boundaries=shot_boundaries,
        creator_brief=options.creator_brief,
        video_path=actual_video_path,
        candidate_frame_dir=workspace / "analysis" / "candidate_frames",
        audio_events=audio_events,
        visual_events=visual_events,
        max_clips=requested_max_clips,
        agentic_video_enabled=options.agentic_video_enabled,
    )
    segments = list(segments[:requested_max_clips])
    if not segments:
        raise PipelineError(
            f"No publishable clips were found for {platform_profile.label}. The source may not contain "
            "enough verifiable highlights, or the available speech/visual evidence may be insufficient. "
            "Try a longer or clearer source, or check the detected shots. No filler clips were created."
        )
    on_progress(68, f"Prepared {len(segments)} candidate moments for review")
    return segments, shot_boundaries


def prepare_youtube(
    url: str,
    api_key: str,
    options: PipelineOptions | None = None,
    on_progress: ProgressCallback | None = None,
) -> PreparedJob:
    """Download/transcribe/analyze a YouTube video without rendering clips yet."""
    options = options or PipelineOptions()
    if not str(api_key or "").strip():
        raise PipelineError("Gemini API key is required. Enter it in the Streamlit sidebar or set GEMINI_API_KEY.")
    if not str(options.model_name or "").strip():
        raise PipelineError("Gemini model name is not configured. Select a model or set GEMINI_MODEL.")
    on_progress = on_progress or _noop_progress
    job_id = new_job_id()
    workspace = create_workspace(TEMP_DIR)
    success = False
    log_event("job_started", job_id=job_id, source_mode="youtube", platform=options.platform, model=options.model_name)
    try:
        video_id = extract_video_id(url)
        if not video_id:
            raise PipelineError("Invalid YouTube URL.")
        on_progress(5, "Fetching YouTube metadata…")
        info = get_video_info(url)
        duration = float(info.get("duration", 0))
        if duration <= 0:
            raise PipelineError("Could not determine the video duration.")
        if duration > MAX_VIDEO_DURATION:
            raise PipelineError(f"Video is too long ({duration:.0f}s). Maximum is {MAX_VIDEO_DURATION:.0f}s.")
        on_progress(10, "YouTube metadata ready")

        on_progress(15, "Extracting YouTube transcript…")
        transcript: list[dict[str, Any]] = []
        transcript_error = None
        try:
            transcript = get_transcript(video_id) or []
        except Exception as exc:
            transcript_error = exc
        has_youtube_transcript = len(transcript) >= 3
        on_progress(22, "YouTube transcript ready" if has_youtube_transcript else "No usable YouTube transcript")

        source_id = video_id
        cached_source_path = _find_cached_youtube_source(video_id, duration)
        if cached_source_path is None:
            video_path = workspace / "source" / f"source_{video_id}.mp4"
            on_progress(28, "Downloading and normalizing source video…")
            downloaded_video_path = Path(download_video(url, video_path))
            # Keep this job on its own downloaded workspace file. The shared
            # cache copy is only an optimization for future jobs.
            _persist_youtube_source(
                downloaded_video_path,
                video_id,
                job_id,
                duration,
            )
            actual_video_path = downloaded_video_path
        else:
            on_progress(28, "Reusing the validated local YouTube source cache…")
            try:
                actual_video_path = _copy_cached_youtube_source(
                    cached_source_path, workspace, video_id,
                )
            except OSError as cache_copy_exc:
                # Cache eviction/copy failures must not leave this job holding
                # a shared path. Fall back to a fresh private download.
                log_event(
                    "youtube_source_cache_copy_failed",
                    video_id=video_id,
                    error=str(cache_copy_exc)[:300],
                )
                video_path = workspace / "source" / f"source_{video_id}.mp4"
                video_path.unlink(missing_ok=True)
                on_progress(28, "Cached source could not be copied; downloading a fresh private source…")
                downloaded_video_path = Path(download_video(url, video_path))
                _persist_youtube_source(
                    downloaded_video_path,
                    video_id,
                    job_id,
                    duration,
                )
                actual_video_path = downloaded_video_path
        source_meta = validate_media_file(actual_video_path, require_audio=False)
        has_audio = bool(source_meta.get("has_audio", False))
        on_progress(38, "Video downloaded and validated")

        on_progress(40, "Generating local word-level transcript from the actual audio…")
        caption_transcript = None
        local_transcript: list[dict[str, Any]] = []
        local_meta: dict[str, Any] = {}
        local_error = None
        if has_audio:
            try:
                local_transcript, local_meta = get_local_transcript(
                    actual_video_path, CACHE_DIR, model_size=LOCAL_WHISPER_MODEL,
                    language=LOCAL_TRANSCRIPT_LANGUAGE,
                    source_identity=f"youtube:{video_id}",
                )
            except Exception as exc:
                local_error = exc
        else:
            local_meta = {"engine": "no audio stream"}
        if len(local_transcript) >= 3:
            transcript = local_transcript
            caption_transcript = local_transcript
            on_progress(43, f"Word-level transcript ready ({local_meta.get('engine', 'local ASR')})")
        elif has_youtube_transcript:
            caption_transcript = transcript
            on_progress(43, "Using YouTube transcript as fallback for captions (estimated word timing)")
        else:
            # Transcript-free sources (gameplay, silent video, music-led edits,
            # action footage) proceed through visual-first scene-window review.
            # ASR failure is not a reason to reject video that has visual evidence.
            transcript = []
            caption_transcript = None
            on_progress(43, "No usable speech transcript; continuing with visual-first discovery")

        # Never attach a secret to metadata returned to the UI or saved in state.
        info = dict(info)
        segments, shot_boundaries = _analyze_candidates(
            workspace=workspace, actual_video_path=actual_video_path,
            transcript=transcript, info=info, source_id=source_id, duration=duration,
            api_key=api_key, options=options, on_progress=on_progress,
            source_has_audio=has_audio,
        )
        prepared = PreparedJob(
            job_id=job_id, workspace=workspace, actual_video_path=actual_video_path,
            transcript=transcript, caption_transcript=caption_transcript, info=info,
            source_id=source_id, duration=duration, options=options,
            shot_boundaries=shot_boundaries, segments=segments, has_audio=has_audio,
        )
        success = True
        return prepared
    except Exception as exc:
        log_event("job_failed", job_id=job_id, error=str(exc))
        raise
    finally:
        if not success:
            remove_workspace(workspace)


def prepare_upload(
    file_path: str | Path,
    api_key: str,
    options: PipelineOptions | None = None,
    on_progress: ProgressCallback | None = None,
) -> PreparedJob:
    """Validate/transcribe/analyze a local video without rendering clips yet."""
    options = options or PipelineOptions()
    if not str(api_key or "").strip():
        raise PipelineError("Gemini API key is required. Enter it in the Streamlit sidebar or set GEMINI_API_KEY.")
    if not str(options.model_name or "").strip():
        raise PipelineError("Gemini model name is not configured. Select a model or set GEMINI_MODEL.")
    on_progress = on_progress or _noop_progress
    job_id = new_job_id()
    workspace = create_workspace(TEMP_DIR)
    success = False
    log_event("job_started", job_id=job_id, source_mode="upload", platform=options.platform, model=options.model_name)
    try:
        src = Path(file_path)
        if not src.exists() or not src.is_file():
            raise PipelineError(f"File not found: {src}")
        allowed_suffixes = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
        suffix = src.suffix.lower()
        if suffix not in allowed_suffixes:
            raise PipelineError(f"Unsupported video file extension: {suffix or '(none)'}. Allowed: {', '.join(sorted(allowed_suffixes))}.")
        size_bytes = src.stat().st_size
        size_limit = MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if size_bytes <= 0:
            raise PipelineError("The uploaded video file is empty.")
        if size_bytes > size_limit:
            raise PipelineError(
                f"Video is {size_bytes / (1024 * 1024):.1f} MB; configured upload limit is {MAX_UPLOAD_SIZE_MB} MB."
            )

        raw_path = workspace / "source" / f"upload_{job_id}{suffix}"
        source_id = _copy_video_and_hash(src, raw_path)
        on_progress(5, "Validating uploaded video…")
        meta = validate_media_file(raw_path, require_audio=False)
        has_audio = bool(meta.get("has_audio", False))
        duration = float(meta["duration"])
        if duration <= 0:
            raise PipelineError("Could not determine the uploaded video's duration.")
        if duration > MAX_VIDEO_DURATION:
            raise PipelineError(f"Video is too long ({duration:.0f}s). Maximum is {MAX_VIDEO_DURATION:.0f}s.")

        on_progress(12, "Checking for embedded subtitles / transcribing…")
        transcript: list[dict[str, Any]] = []
        transcript_meta: dict[str, Any] = {"engine": "no audio stream" if not has_audio else "unavailable"}
        if has_audio:
            try:
                transcript, transcript_meta = get_local_transcript(
                    raw_path, CACHE_DIR, model_size=LOCAL_WHISPER_MODEL,
                    language=options.local_language or LOCAL_TRANSCRIPT_LANGUAGE,
                    source_identity=f"upload:{source_id}",
                )
            except Exception as exc:
                transcript_meta = {"engine": "ASR unavailable", "error": str(exc)[:240]}
        on_progress(20, "Normalizing uploaded video to H.264/AAC…")
        actual_video_path = Path(ensure_h264_mp4(raw_path))
        title = options.title.strip() or src.stem
        info: dict[str, Any] = {
            "id": source_id, "title": title, "thumbnail": None, "duration": duration,
            "uploader": "Local Upload", "view_count": 0, "description": "", "url": None,
        }
        if len(transcript) >= 3:
            on_progress(30, f"Transcript ready ({transcript_meta.get('engine', 'local transcription')})")
        else:
            transcript = []
            on_progress(30, "No usable transcript; continuing with visual-first discovery")
        segments, shot_boundaries = _analyze_candidates(
            workspace=workspace, actual_video_path=actual_video_path,
            transcript=transcript, info=info, source_id=source_id, duration=duration,
            api_key=api_key, options=options, on_progress=on_progress,
            source_has_audio=has_audio,
        )
        prepared = PreparedJob(
            job_id=job_id, workspace=workspace, actual_video_path=actual_video_path,
            transcript=transcript, caption_transcript=transcript, info=info,
            source_id=source_id, duration=duration, options=options,
            shot_boundaries=shot_boundaries, segments=segments, has_audio=has_audio,
        )
        success = True
        return prepared
    except Exception as exc:
        log_event("job_failed", job_id=job_id, error=str(exc))
        raise
    finally:
        if not success:
            remove_workspace(workspace)


def _replace_segment_boundaries(segment: Any, start: float, end: float) -> Any:
    """Return a segment with edited boundaries without mutating the AI result."""
    if hasattr(segment, "model_copy"):
        return segment.model_copy(update={"start_time": float(start), "end_time": float(end)})
    import copy
    updated = copy.copy(segment)
    setattr(updated, "start_time", float(start))
    setattr(updated, "end_time", float(end))
    return updated


def render_prepared(
    prepared: PreparedJob,
    selected_segments: list[Any] | None = None,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Render user-approved candidates and clean only this job's workspace."""
    if prepared._consumed:
        raise PipelineError("This prepared job was already rendered or cleaned up. Analyze the source again to create a new draft.")
    prepared._consumed = True
    on_progress = on_progress or _noop_progress
    options = prepared.options
    source_segments = list(prepared.segments if selected_segments is None else selected_segments)
    if not source_segments:
        prepared._consumed = False
        raise PipelineError("Select at least one candidate clip before rendering.")
    checked_segments: list[Any] = []
    speaker_turns: list[dict[str, Any]] = []
    speaker_report: dict[str, Any] = {"enabled": False, "status": "disabled"}

    for index, segment in enumerate(source_segments, start=1):
        start = float(getattr(segment, "start_time", -1))
        end = float(getattr(segment, "end_time", -1))
        if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end > prepared.duration or end <= start:
            prepared._consumed = False
            raise PipelineError(f"Candidate #{index} has invalid boundaries ({start:.2f}–{end:.2f}s).")
        if end - start < MIN_CLIP_DURATION or end - start > MAX_CLIP_DURATION:
            prepared._consumed = False
            raise PipelineError(
                f"Candidate #{index} must be between {MIN_CLIP_DURATION:g} and {MAX_CLIP_DURATION:g} seconds."
            )
        checked_segments.append(_replace_segment_boundaries(segment, start, end))
    if options.speaker_intelligence_enabled:
        if not prepared.has_audio:
            speaker_report = {
                "enabled": True, "status": "fallback",
                "reason": "The source has no audio stream.",
            }
        elif str(options.reframing_override or "auto").lower() != "auto":
            speaker_report = {
                "enabled": True, "status": "skipped",
                "reason": "Speaker-guided selection is currently used by AUTO reframing; the selected manual mode was preserved.",
            }
        else:
            on_progress(2, "Running optional local speaker diarization…")
            try:
                from modules.speaker_intelligence import diarize_video
                speaker_turns, diarization_metadata = diarize_video(
                    prepared.actual_video_path,
                    Path(CACHE_DIR) / "speaker_intelligence",
                    cache_key=prepared.source_id,
                )
                if speaker_turns:
                    speaker_report = {
                        "enabled": True, "status": "ready",
                        **diarization_metadata,
                    }
                else:
                    speaker_report = {
                        "enabled": True, "status": "fallback",
                        **diarization_metadata,
                        "reason": "No speaker turns were found in the source audio.",
                    }
                log_event(
                    "speaker_diarization_complete",
                    job_id=prepared.job_id,
                    status=speaker_report.get("status"),
                    speaker_count=speaker_report.get("speaker_count", 0),
                    turn_count=speaker_report.get("turn_count", 0),
                    cache_hit=speaker_report.get("cache_hit", False),
                )
            except Exception as speaker_exc:
                speaker_turns = []
                speaker_report = {
                    "enabled": True, "status": "fallback",
                    "reason": f"{type(speaker_exc).__name__}: {str(speaker_exc)[:500]}",
                }
                log_event(
                    "speaker_diarization_failed",
                    job_id=prepared.job_id,
                    error_type=type(speaker_exc).__name__,
                    error=str(speaker_exc)[:500],
                )

    try:
        transcript_for_render = prepared.caption_transcript or prepared.transcript
        clips, failures = _render_all(
            job_id=prepared.job_id, segments=checked_segments,
            actual_video_path=prepared.actual_video_path,
            transcript_for_render=transcript_for_render,
            shot_boundaries=prepared.shot_boundaries, source_id=prepared.source_id,
            options=options, on_progress=on_progress,
            speaker_turns=speaker_turns,
            source_has_audio=prepared.has_audio, source_duration=prepared.duration,
        )
        if not clips:
            raise PipelineError(
                "All selected clips failed final rendering/quality control.\n" + "\n".join(failures)
            )
        on_progress(100, "Done")
        log_event("job_finished", job_id=prepared.job_id, clips=len(clips), rejected=len(failures))
        return PipelineResult(
            job_id=prepared.job_id, info=prepared.info, source_id=prepared.source_id,
            platform=options.platform, clips=clips, render_failures=failures,
            shot_boundaries=prepared.shot_boundaries,
            speaker_intelligence=speaker_report,
        )
    finally:
        remove_workspace(prepared.workspace)


def create_candidate_preview(prepared: PreparedJob, index: int, segment: Any) -> str:
    """Create a low-resolution source-timeline preview for candidate review."""
    if prepared._consumed or not prepared.workspace.exists():
        raise PipelineError("Candidate preview is no longer available; analyze the source again.")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise PipelineError("FFmpeg was not found. Install FFmpeg and ensure it is on PATH.")
    start = float(segment.start_time)
    end = float(segment.end_time)
    if start < 0 or end > prepared.duration or end - start < 0.2:
        raise PipelineError("Candidate preview boundaries are invalid.")
    preview_dir = prepared.workspace / "candidates" / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    edit_ranges = getattr(segment, "edit_ranges", None) or []
    ranges_digest = hashlib.sha1(json.dumps(edit_ranges, sort_keys=True).encode("utf-8")).hexdigest()[:8] if edit_ranges else "linear"
    target = preview_dir / f"candidate_{index:02d}_{int(start * 1000)}_{int(end * 1000)}_{ranges_digest}.mp4"
    if target.exists() and target.stat().st_size > 0:
        return str(target)
    preview_source = prepared.actual_video_path
    if edit_ranges:
        montage_target = preview_dir / f"timeline_{index:02d}_{ranges_digest}.mp4"
        try:
            preview_source, _preview_edl = create_timeline_montage(
                ffmpeg, prepared.actual_video_path, montage_target, edit_ranges,
                source_duration=prepared.duration, clip_start=start, clip_end=end,
                has_audio=prepared.has_audio,
            )
        except Exception as exc:
            raise PipelineError(f"Could not assemble timeline preview: {exc}") from exc
        start, end = 0.0, sum(float(item["end"]) - float(item["start"]) for item in edit_ranges)
    command = [
        ffmpeg, "-y", "-hide_banner", "-v", "error", "-ss", f"{start:.3f}",
        "-i", str(preview_source), "-t", f"{end - start:.3f}",
        "-vf", "scale=360:640:force_original_aspect_ratio=decrease,pad=360:640:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(target),
    ]
    result = run_command(command, timeout=300)
    if result.returncode != 0 or not target.exists() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        detail = (result.stderr or result.stdout or "unknown FFmpeg error").strip()
        raise PipelineError(f"Could not create candidate preview: {detail[-800:]}")
    return str(target)


def run_youtube(
    url: str,
    api_key: str,
    options: PipelineOptions | None = None,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    prepared = prepare_youtube(url, api_key, options, on_progress)
    return render_prepared(prepared, on_progress=on_progress)


def run_upload(
    file_path: str | Path,
    api_key: str,
    options: PipelineOptions | None = None,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    prepared = prepare_upload(file_path, api_key, options, on_progress)
    return render_prepared(prepared, on_progress=on_progress)

