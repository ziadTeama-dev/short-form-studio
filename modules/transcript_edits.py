"""Helpers for safe, candidate-local transcript/caption word corrections.

The original transcript records remain unchanged. Corrections are copied into
per-candidate overrides while preserving each cue's source timestamp/duration.
"""
from __future__ import annotations

from typing import Any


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
