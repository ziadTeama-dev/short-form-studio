"""Canonical, non-destructive edit timeline for clip rendering and sidecars.

All source media timestamps remain immutable. Retained source ranges map to a
monotonic, zero-based final timeline; removed intervals are represented as
explicit edits. The schema also reserves time-aligned slots for overlays and
B-roll so downstream systems can share one edit contract without changing the
source media.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
_EPSILON = 1e-6


@dataclass(frozen=True)
class TimelineSegment:
    """A retained source interval mapped to the output timeline."""
    source_start: float
    source_end: float
    output_start: float
    output_end: float
    speed: float = 1.0
    kind: str = "source"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_duration(self) -> float:
        return max(0.0, self.source_end - self.source_start)

    @property
    def output_duration(self) -> float:
        return max(0.0, self.output_end - self.output_start)


@dataclass(frozen=True)
class TimelineEdit:
    """An explicit edit event, including removed silence and future overlays."""
    kind: str
    source_start: float | None = None
    source_end: float | None = None
    output_start: float | None = None
    output_end: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EditDecisionList:
    """Canonical mapping between source time and final rendered time."""
    source_duration: float
    clip_source_start: float
    clip_source_end: float
    segments: list[TimelineSegment] = field(default_factory=list)
    edits: list[TimelineEdit] = field(default_factory=list)
    overlays: list[dict[str, Any]] = field(default_factory=list)
    broll_insertions: list[dict[str, Any]] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def output_duration(self) -> float:
        return max((segment.output_end for segment in self.segments), default=0.0)

    @classmethod
    def from_kept_ranges(
        cls,
        clip_source_start: float,
        clip_source_end: float,
        kept_ranges: Iterable[tuple[float, float]] | None = None,
        *,
        source_duration: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EditDecisionList":
        """Build output mapping from clip-relative retained ranges.

        ``kept_ranges`` follows ``audio_engine.plan_jump_cuts`` semantics and
        is relative to ``clip_source_start``. If omitted, the clip is linear.
        """
        start = float(clip_source_start)
        end = float(clip_source_end)
        if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
            raise ValueError("clip source boundaries must be finite and end after start")
        duration = end - start
        ranges = list(kept_ranges or [(0.0, duration)])
        normalized: list[tuple[float, float]] = []
        cursor = 0.0
        for raw_start, raw_end in sorted((float(a), float(b)) for a, b in ranges):
            if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
                raise ValueError("kept ranges must be finite")
            a = max(0.0, min(duration, raw_start))
            b = max(0.0, min(duration, raw_end))
            if b - a <= _EPSILON:
                continue
            if a < cursor - _EPSILON:
                raise ValueError("kept ranges cannot overlap")
            normalized.append((a, b))
            cursor = b
        if not normalized:
            raise ValueError("timeline must retain at least one non-empty source interval")

        output_cursor = 0.0
        segments: list[TimelineSegment] = []
        edits: list[TimelineEdit] = []
        src_cursor = 0.0
        for local_start, local_end in normalized:
            if local_start > src_cursor + _EPSILON:
                edits.append(TimelineEdit(
                    kind="remove",
                    source_start=round(start + src_cursor, 6),
                    source_end=round(start + local_start, 6),
                    output_start=round(output_cursor, 6),
                    output_end=round(output_cursor, 6),
                    metadata={"reason": "internal_cut"},
                ))
            kept_duration = local_end - local_start
            segments.append(TimelineSegment(
                source_start=round(start + local_start, 6),
                source_end=round(start + local_end, 6),
                output_start=round(output_cursor, 6),
                output_end=round(output_cursor + kept_duration, 6),
            ))
            output_cursor += kept_duration
            src_cursor = local_end
        if src_cursor < duration - _EPSILON:
            edits.append(TimelineEdit(
                kind="remove",
                source_start=round(start + src_cursor, 6),
                source_end=round(end, 6),
                output_start=round(output_cursor, 6),
                output_end=round(output_cursor, 6),
                metadata={"reason": "internal_cut"},
            ))
        return cls(
            source_duration=float(source_duration if source_duration is not None else end),
            clip_source_start=start,
            clip_source_end=end,
            segments=segments,
            edits=edits,
            metadata=dict(metadata or {}),
        )

    def map_source_time(self, source_time: float) -> float | None:
        """Map one source timestamp to output time, or None if it was cut."""
        time = float(source_time)
        for segment in self.segments:
            if segment.source_start - _EPSILON <= time <= segment.source_end + _EPSILON:
                return segment.output_start + (time - segment.source_start) / max(_EPSILON, segment.speed)
        return None

    def map_output_time(self, output_time: float) -> float | None:
        """Map output timestamp back to source time.

        Output intervals are treated as half-open at internal edit boundaries,
        so a timestamp exactly at a cut resolves to the incoming segment's
        first source frame instead of the outgoing segment's last timestamp.
        The final segment includes its endpoint for duration queries.
        """
        time = float(output_time)
        for index, segment in enumerate(self.segments):
            is_last = index == len(self.segments) - 1
            inside = (
                segment.output_start - _EPSILON <= time < segment.output_end - _EPSILON
                or (is_last and time <= segment.output_end + _EPSILON)
            )
            if inside:
                return segment.source_start + (time - segment.output_start) * segment.speed
        return None

    def map_transcript(self, transcript: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Return copied cues remapped to the final output timeline.

        Cues falling entirely in removed material are omitted. A cue crossing
        an edit boundary is clipped to retained source time rather than being
        allowed to drift into the next shot.
        """
        mapped: list[dict[str, Any]] = []
        for cue in transcript or []:
            try:
                cue_start = float(cue.get("start", 0.0))
                cue_duration = max(0.0, float(cue.get("duration", 0.0)))
            except (TypeError, ValueError):
                continue
            cue_end = cue_start + cue_duration
            if cue_duration <= _EPSILON:
                output_start = self.map_source_time(cue_start)
                if output_start is not None:
                    new_cue = dict(cue)
                    new_cue["start"] = round(output_start, 4)
                    new_cue["duration"] = 0.0
                    mapped.append(new_cue)
                continue
            for segment in self.segments:
                intersection_start = max(cue_start, segment.source_start)
                intersection_end = min(cue_end, segment.source_end)
                if intersection_end - intersection_start <= 0.015:
                    continue
                output_start = segment.output_start + (intersection_start - segment.source_start) / max(_EPSILON, segment.speed)
                output_end = segment.output_start + (intersection_end - segment.source_start) / max(_EPSILON, segment.speed)
                new_cue = dict(cue)
                new_cue["start"] = round(output_start, 4)
                new_cue["duration"] = round(max(0.0, output_end - output_start), 4)
                mapped.append(new_cue)
        mapped.sort(key=lambda item: (float(item.get("start", 0.0)), str(item.get("text", ""))))
        return mapped

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return str(target)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EditDecisionList":
        return cls(
            source_duration=float(payload.get("source_duration", 0.0)),
            clip_source_start=float(payload.get("clip_source_start", 0.0)),
            clip_source_end=float(payload.get("clip_source_end", 0.0)),
            segments=[TimelineSegment(**item) for item in payload.get("segments", [])],
            edits=[TimelineEdit(**item) for item in payload.get("edits", [])],
            overlays=list(payload.get("overlays", [])),
            broll_insertions=list(payload.get("broll_insertions", [])),
            schema_version=int(payload.get("schema_version", SCHEMA_VERSION)),
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EditDecisionList":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
