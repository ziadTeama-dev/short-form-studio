"""Helpers for safe, candidate-local transcript/caption word corrections.

The original transcript records remain unchanged. Corrections are copied into
per-candidate overrides while preserving each cue's source timestamp/duration.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable


_SENTENCE_END = re.compile(r"[.!?؟。؛;…][\"'»’”)}\]]*$")
_EPS = 1e-6


def cues_for_interval(
    transcript: list[dict[str, Any]] | None,
    start_time: float,
    end_time: float,
) -> list[dict[str, Any]]:
    """Copy non-empty transcript cues overlapping a source interval."""
    selected: list[dict[str, Any]] = []
    start_bound = float(start_time)
    end_bound = float(end_time)
    for entry in transcript or []:
        try:
            start = float(entry.get("start", 0.0))
            duration = max(0.0, float(entry.get("duration", 0.0)))
        except (TypeError, ValueError):
            continue
        text = str(entry.get("text", "") or "")
        if text.strip() and start + duration > start_bound and start < end_bound:
            selected.append(dict(entry))
    return selected


def apply_cue_text_corrections(
    original_cues: list[dict[str, Any]],
    edited_lines: str,
) -> list[dict[str, Any]]:
    """Return corrected cue copies while requiring timing-preserving alignment.

    Each line maps to exactly one original cue, so edits cannot silently shift
    word timing or change the source transcript. Adding/removing lines is
    rejected; a caller can then retain the original cues instead.
    """
    if not original_cues:
        if str(edited_lines or "").strip():
            raise ValueError("There are no transcript cues to correct in this interval.")
        return []
    lines = str(edited_lines or "").splitlines()
    if len(lines) != len(original_cues):
        raise ValueError(
            f"Keep exactly {len(original_cues)} lines to preserve cue timing; received {len(lines)}."
        )
    if any(not line.strip() for line in lines):
        raise ValueError("Corrected cue text cannot be blank. Keep the original line if unsure.")
    corrected = []
    for cue, line in zip(original_cues, lines):
        row = dict(cue)
        row["text"] = line.strip()
        corrected.append(row)
    return corrected


def cues_overlapping_ranges(
    cues: Iterable[dict[str, Any]] | None,
    ranges: Iterable[Any] | None,
) -> list[dict[str, Any]]:
    """Copy transcript cues that overlap at least one currently retained range."""
    parsed_ranges: list[tuple[float, float]] = []
    for item in ranges or []:
        try:
            if isinstance(item, dict):
                start = float(item.get("start", item.get("source_start")))
                end = float(item.get("end", item.get("source_end")))
            else:
                start, end = float(item[0]), float(item[1])
        except (TypeError, ValueError, KeyError, IndexError):
            continue
        if math.isfinite(start) and math.isfinite(end) and end > start:
            parsed_ranges.append((start, end))
    if not parsed_ranges:
        return []

    result: list[dict[str, Any]] = []
    for cue in cues or []:
        try:
            start = float(cue.get("start", 0.0))
            duration = max(0.0, float(cue.get("duration", 0.0)))
        except (TypeError, ValueError):
            continue
        end = start + duration
        if not math.isfinite(start) or not math.isfinite(end) or not str(cue.get("text", "") or "").strip():
            continue
        if any(end > range_start + _EPS and start < range_end - _EPS for range_start, range_end in parsed_ranges):
            result.append(dict(cue))
    return result


def group_transcript_cues(
    cues: Iterable[dict[str, Any]] | None,
    *,
    max_group_seconds: float = 4.5,
    max_gap_seconds: float = 0.8,
) -> list[dict[str, Any]]:
    """Group timed transcript cues into short, selectable phrases.

    Grouping uses only cue text punctuation and timestamps; it never infers
    sentence meaning. Long groups are split to keep the removal UI manageable.
    Each result retains its source cue copies and exact source time boundaries.
    """
    max_group_seconds = float(max_group_seconds)
    max_gap_seconds = float(max_gap_seconds)
    if not (math.isfinite(max_group_seconds) and max_group_seconds > 0):
        raise ValueError("max_group_seconds must be a positive finite value")
    if not (math.isfinite(max_gap_seconds) and max_gap_seconds >= 0):
        raise ValueError("max_gap_seconds must be a non-negative finite value")

    clean: list[dict[str, Any]] = []
    for cue in cues or []:
        try:
            start = float(cue.get("start", 0.0))
            duration = max(0.0, float(cue.get("duration", 0.0)))
        except (TypeError, ValueError):
            continue
        text = str(cue.get("text", "") or "").strip()
        if not text or not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
            continue
        clean.append({**dict(cue), "start": start, "duration": duration, "text": text})
    clean.sort(key=lambda row: (row["start"], row["duration"]))

    grouped: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        if not current:
            return
        start = float(current[0]["start"])
        end = max(float(row["start"]) + float(row["duration"]) for row in current)
        grouped.append({
            "start": round(start, 4),
            "end": round(end, 4),
            "text": " ".join(str(row["text"]) for row in current).strip(),
            "cues": [dict(row) for row in current],
        })
        current.clear()

    for cue in clean:
        cue_start = float(cue["start"])
        cue_end = cue_start + float(cue["duration"])
        if current:
            previous = current[-1]
            previous_end = float(previous["start"]) + float(previous["duration"])
            group_start = float(current[0]["start"])
            previous_ends_sentence = bool(_SENTENCE_END.search(str(previous["text"])))
            should_break = (
                cue_start - previous_end > max_gap_seconds
                or previous_ends_sentence
                or cue_end - group_start > max_group_seconds
            )
            if should_break:
                flush()
        current.append(cue)
    flush()
    return grouped


def subtract_intervals_from_ranges(
    ranges: Iterable[Any],
    cut_intervals: Iterable[Any],
    *,
    padding_seconds: float = 0.08,
    min_piece_seconds: float = 0.25,
    max_pieces: int = 30,
) -> list[dict[str, float]]:
    """Cut source-time intervals out of retained ranges without changing source media.

    The existing output order of ``ranges`` is preserved. Cut intervals are
    expanded by a small configurable pad to reduce retaining clipped word edges.
    Tiny leftover fragments are discarded rather than exported as clicks.
    """
    padding_seconds = float(padding_seconds)
    min_piece_seconds = float(min_piece_seconds)
    if not math.isfinite(padding_seconds) or padding_seconds < 0:
        raise ValueError("padding_seconds must be finite and non-negative")
    if not math.isfinite(min_piece_seconds) or min_piece_seconds <= 0:
        raise ValueError("min_piece_seconds must be positive and finite")
    if int(max_pieces) < 1:
        raise ValueError("max_pieces must be at least one")

    def parse_range(value: Any) -> tuple[float, float]:
        if isinstance(value, dict):
            start = float(value.get("start", value.get("source_start")))
            end = float(value.get("end", value.get("source_end")))
        else:
            start, end = float(value[0]), float(value[1])
        if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and end > start):
            raise ValueError("Source intervals must have finite, non-negative starts and positive duration")
        return start, end

    original = [parse_range(item) for item in ranges]
    if not original:
        raise ValueError("There is no retained timeline material to edit")
    cuts: list[tuple[float, float]] = []
    for item in cut_intervals:
        start, end = parse_range(item)
        start = max(0.0, start - padding_seconds)
        end += padding_seconds
        cuts.append((start, end))
    if not cuts:
        raise ValueError("Select at least one transcript phrase to remove")

    cuts.sort()
    merged_cuts: list[tuple[float, float]] = []
    for start, end in cuts:
        if merged_cuts and start <= merged_cuts[-1][1] + _EPS:
            merged_cuts[-1] = (merged_cuts[-1][0], max(merged_cuts[-1][1], end))
        else:
            merged_cuts.append((start, end))

    result: list[tuple[float, float]] = []
    changed = False
    for range_start, range_end in original:
        fragments = [(range_start, range_end)]
        for cut_start, cut_end in merged_cuts:
            next_fragments: list[tuple[float, float]] = []
            for start, end in fragments:
                if cut_end <= start + _EPS or cut_start >= end - _EPS:
                    next_fragments.append((start, end))
                    continue
                changed = True
                left_end = min(end, cut_start)
                right_start = max(start, cut_end)
                if left_end - start >= min_piece_seconds - _EPS:
                    next_fragments.append((start, left_end))
                if end - right_start >= min_piece_seconds - _EPS:
                    next_fragments.append((right_start, end))
            fragments = next_fragments
            if not fragments:
                break
        result.extend(fragments)

    if not changed:
        raise ValueError("The selected phrase does not overlap any currently retained timeline range")
    if not result:
        raise ValueError("This removal would delete the entire clip; undo or select a smaller phrase")
    if len(result) > int(max_pieces):
        raise ValueError(f"This removal would create more than {int(max_pieces)} timeline pieces")
    return [{"start": round(start, 4), "end": round(end, 4)} for start, end in result]
