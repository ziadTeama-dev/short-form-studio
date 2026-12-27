"""Non-destructive multi-segment timeline editing helpers.

Ranges always refer to immutable source-media timestamps. Their list order is
output order, so creators can split, trim, remove, and reorder pieces without
rewriting the original source file.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Iterable

from .edit_timeline import EditDecisionList, TimelineEdit, TimelineSegment

MIN_PIECE_SECONDS = 0.25
MAX_TIMELINE_PIECES = 30
MIN_OUTPUT_SECONDS = 8.0
MAX_OUTPUT_SECONDS = 90.0
_EPS = 1e-6


def _as_range(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        start, end = value.get("start", value.get("source_start")), value.get("end", value.get("source_end"))
    else:
        start, end = value[0], value[1]
    start, end = float(start), float(end)
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError("Timeline boundaries must be finite numbers.")
    return start, end


def serializable_ranges(ranges: Iterable[Any]) -> list[dict[str, float]]:
    return [{"start": round(start, 4), "end": round(end, 4)} for start, end in map(_as_range, ranges)]


def default_ranges(start: float, end: float) -> list[dict[str, float]]:
    return serializable_ranges([(start, end)])


def is_default_ranges(ranges: Iterable[Any], start: float, end: float, *, tolerance: float = 0.025) -> bool:
    try:
        items = list(map(_as_range, ranges))
    except (TypeError, ValueError, KeyError, IndexError):
        return False
    return len(items) == 1 and abs(items[0][0] - float(start)) <= tolerance and abs(items[0][1] - float(end)) <= tolerance


def validate_ranges(
    ranges: Iterable[Any],
    clip_start: float,
    clip_end: float,
    *,
    min_piece_seconds: float = MIN_PIECE_SECONDS,
    min_total_seconds: float = MIN_OUTPUT_SECONDS,
    max_total_seconds: float = MAX_OUTPUT_SECONDS,
) -> list[dict[str, float]]:
    """Validate source intervals and return normalized ordered pieces.

    Output ordering may be non-chronological, but source time may not overlap:
    that guard prevents accidental duplication of audio/dialogue in the export.
    """
    start_bound, end_bound = float(clip_start), float(clip_end)
    if not (math.isfinite(start_bound) and math.isfinite(end_bound) and start_bound >= 0 and end_bound > start_bound):
        raise ValueError("Candidate source boundaries are invalid.")
    parsed = list(map(_as_range, ranges))
    if not parsed:
        raise ValueError("Keep at least one timeline piece.")
    if len(parsed) > MAX_TIMELINE_PIECES:
        raise ValueError(f"A clip can contain at most {MAX_TIMELINE_PIECES} timeline pieces.")
    for index, (start, end) in enumerate(parsed, 1):
        if start < start_bound - _EPS or end > end_bound + _EPS or end <= start:
            raise ValueError(f"Piece {index} must stay inside the candidate boundaries.")
        if end - start < min_piece_seconds - _EPS:
            raise ValueError(f"Piece {index} must be at least {min_piece_seconds:.2f} seconds long.")
    chronological = sorted(parsed)
    for previous, current in zip(chronological, chronological[1:]):
        if current[0] < previous[1] - _EPS:
            raise ValueError("Timeline pieces cannot overlap in source time; this avoids duplicating dialogue.")
    total = sum(end - start for start, end in parsed)
    if total < min_total_seconds - _EPS:
        raise ValueError(f"Kept material must total at least {min_total_seconds:.0f} seconds for export.")
    if total > max_total_seconds + _EPS:
        raise ValueError(f"Kept material cannot exceed {max_total_seconds:.0f} seconds for one export.")
    return serializable_ranges(parsed)


def split_piece(ranges: Iterable[Any], index: int, split_at: float) -> list[dict[str, float]]:
    items = serializable_ranges(ranges)
    if index < 0 or index >= len(items):
        raise IndexError("Selected timeline piece does not exist.")
    start, end = _as_range(items[index])
    split_at = float(split_at)
    if not math.isfinite(split_at) or split_at - start < MIN_PIECE_SECONDS or end - split_at < MIN_PIECE_SECONDS:
        raise ValueError(f"Split point must leave at least {MIN_PIECE_SECONDS:.2f} seconds on each side.")
    items[index:index + 1] = [{"start": round(start, 4), "end": round(split_at, 4)},
                              {"start": round(split_at, 4), "end": round(end, 4)}]
    if len(items) > MAX_TIMELINE_PIECES:
        raise ValueError(f"A clip can contain at most {MAX_TIMELINE_PIECES} timeline pieces.")
    return items


def trim_piece(ranges: Iterable[Any], index: int, start: float, end: float, clip_start: float, clip_end: float) -> list[dict[str, float]]:
    items = serializable_ranges(ranges)
    if index < 0 or index >= len(items):
        raise IndexError("Selected timeline piece does not exist.")
    items[index] = {"start": float(start), "end": float(end)}
    return validate_ranges(items, clip_start, clip_end, min_total_seconds=0.01)


def delete_piece(ranges: Iterable[Any], index: int, clip_start: float, clip_end: float) -> list[dict[str, float]]:
    items = serializable_ranges(ranges)
    if index < 0 or index >= len(items):
        raise IndexError("Selected timeline piece does not exist.")
    if len(items) == 1:
        raise ValueError("The last timeline piece cannot be deleted. Reset the timeline to keep the full candidate instead.")
    items.pop(index)
    # During an editing operation a creator may temporarily have fewer than 8
    # seconds retained; final render validation remains strict.
    return validate_ranges(items, clip_start, clip_end, min_total_seconds=0.01)


def move_piece(ranges: Iterable[Any], index: int, direction: int) -> list[dict[str, float]]:
    items = serializable_ranges(ranges)
    if index < 0 or index >= len(items):
        raise IndexError("Selected timeline piece does not exist.")
    target = index + (-1 if direction < 0 else 1)
    if target < 0 or target >= len(items):
        return items
    items[index], items[target] = items[target], items[index]
    return items


def build_edit_timeline(
    ranges: Iterable[Any],
    *,
    clip_start: float,
    clip_end: float,
    source_duration: float,
    metadata: dict[str, Any] | None = None,
) -> EditDecisionList:
    """Build an EDL whose segment list is in final output order."""
    items = validate_ranges(ranges, clip_start, clip_end, min_total_seconds=0.01)
    cursor = 0.0
    segments: list[TimelineSegment] = []
    for start, end in map(_as_range, items):
        segments.append(TimelineSegment(
            source_start=start, source_end=end,
            output_start=round(cursor, 6), output_end=round(cursor + (end - start), 6),
            kind="source", metadata={"manual_timeline_edit": True},
        ))
        cursor += end - start
    edits: list[TimelineEdit] = []
    source_coverage = sorted(map(_as_range, items))
    covered_cursor = float(clip_start)
    for start, end in source_coverage:
        if start > covered_cursor + _EPS:
            edits.append(TimelineEdit(
                kind="remove", source_start=round(covered_cursor, 6), source_end=round(start, 6),
                metadata={"reason": "manual_timeline_cut"},
            ))
        covered_cursor = max(covered_cursor, end)
    if covered_cursor < float(clip_end) - _EPS:
        edits.append(TimelineEdit(
            kind="remove", source_start=round(covered_cursor, 6), source_end=round(float(clip_end), 6),
            metadata={"reason": "manual_timeline_cut"},
        ))
    return EditDecisionList(
        source_duration=float(source_duration), clip_source_start=float(clip_start),
        clip_source_end=float(clip_end), segments=segments, edits=edits,
        metadata={"manual_timeline_edit": True, "output_order_source_ranges": items, **(metadata or {})},
    )


def compose_edit_timelines(source_to_montage: EditDecisionList, montage_to_output: EditDecisionList) -> EditDecisionList:
    """Compose source→montage and montage→final EDLs into source→final."""
    composed: list[TimelineSegment] = []
    for rendered in montage_to_output.segments:
        for source_piece in source_to_montage.segments:
            a = max(rendered.source_start, source_piece.output_start)
            b = min(rendered.source_end, source_piece.output_end)
            if b - a <= 0.005:
                continue
            output_start = rendered.output_start + (a - rendered.source_start) / max(_EPS, rendered.speed)
            output_end = rendered.output_start + (b - rendered.source_start) / max(_EPS, rendered.speed)
            source_start = source_piece.source_start + (a - source_piece.output_start) * source_piece.speed
            source_end = source_piece.source_start + (b - source_piece.output_start) * source_piece.speed
            if output_end - output_start <= _EPS or source_end - source_start <= _EPS:
                continue
            composed.append(TimelineSegment(
                source_start=round(source_start, 6), source_end=round(source_end, 6),
                output_start=round(output_start, 6), output_end=round(output_end, 6),
                speed=source_piece.speed * rendered.speed, kind="source",
                metadata={"manual_timeline_edit": True},
            ))
    composed.sort(key=lambda seg: (seg.output_start, seg.output_end))
    if not composed:
        raise ValueError("Could not compose the manual timeline with the final render timeline.")
    # Recompute removal records in canonical source time. The intermediate
    # timeline may have its own jump-cut records, whose source coordinates are
    # montage-relative and must never leak into the exported source EDL.
    removed_edits: list[TimelineEdit] = []
    coverage = sorted((seg.source_start, seg.source_end) for seg in composed)
    cursor = float(source_to_montage.clip_source_start)
    for start, end in coverage:
        if start > cursor + 0.005:
            removed_edits.append(TimelineEdit(
                kind="remove", source_start=round(cursor, 6), source_end=round(start, 6),
                metadata={"reason": "manual_timeline_or_pacing_cut"},
            ))
        cursor = max(cursor, end)
    if cursor < float(source_to_montage.clip_source_end) - 0.005:
        removed_edits.append(TimelineEdit(
            kind="remove", source_start=round(cursor, 6),
            source_end=round(float(source_to_montage.clip_source_end), 6),
            metadata={"reason": "manual_timeline_or_pacing_cut"},
        ))
    return EditDecisionList(
        source_duration=source_to_montage.source_duration,
        clip_source_start=float(source_to_montage.clip_source_start),
        clip_source_end=float(source_to_montage.clip_source_end),
        segments=composed, edits=removed_edits,
        overlays=list(source_to_montage.overlays), broll_insertions=list(source_to_montage.broll_insertions),
        metadata={**source_to_montage.metadata, "post_render_timeline": montage_to_output.to_dict()},
    )


def create_timeline_montage(
    ffmpeg: str,
    source_path: str | Path,
    output_path: str | Path,
    ranges: Iterable[Any],
    *,
    source_duration: float,
    clip_start: float,
    clip_end: float,
    has_audio: bool,
    timeout: int = 300,
) -> tuple[str, EditDecisionList]:
    """Lossily create an intermediate montage; original source stays immutable."""
    source = Path(source_path).expanduser().resolve()
    target = Path(output_path).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise ValueError("Source video is missing or empty.")
    normalized = validate_ranges(ranges, clip_start, clip_end)
    target.parent.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    concat_inputs: list[str] = []
    for index, item in enumerate(normalized):
        start, end = _as_range(item)
        filters.append(f"[0:v:0]trim=start={start:.4f}:end={end:.4f},setpts=PTS-STARTPTS[v{index}]")
        concat_inputs.append(f"[v{index}]")
        if has_audio:
            filters.append(f"[0:a:0]atrim=start={start:.4f}:end={end:.4f},asetpts=PTS-STARTPTS[a{index}]")
            concat_inputs.append(f"[a{index}]")
    if has_audio:
        filters.append("".join(concat_inputs) + f"concat=n={len(normalized)}:v=1:a=1[vout][aout]")
    else:
        filters.append("".join(concat_inputs) + f"concat=n={len(normalized)}:v=1:a=0[vout]")
    command = [ffmpeg, "-y", "-hide_banner", "-v", "error", "-i", str(source),
               "-filter_complex", ";".join(filters), "-map", "[vout]"]
    if has_audio:
        command += ["-map", "[aout]"]
    command += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p"]
    if has_audio:
        command += ["-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
    command += ["-movflags", "+faststart", str(target)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0 or not target.is_file() or target.stat().st_size <= 0:
        target.unlink(missing_ok=True)
        detail = (result.stderr or result.stdout or "unknown FFmpeg error").strip()
        raise RuntimeError(f"Could not assemble timeline pieces with FFmpeg: {detail[-1200:]}")
    edl = build_edit_timeline(
        normalized, clip_start=clip_start, clip_end=clip_end,
        source_duration=source_duration, metadata={"montage_path_name": target.name},
    )
    return str(target), edl


__all__ = [
    "MIN_PIECE_SECONDS", "MAX_TIMELINE_PIECES", "MIN_OUTPUT_SECONDS", "MAX_OUTPUT_SECONDS",
    "serializable_ranges", "default_ranges", "is_default_ranges", "validate_ranges",
    "split_piece", "trim_piece", "delete_piece", "move_piece", "build_edit_timeline",
    "compose_edit_timelines", "create_timeline_montage",
]
