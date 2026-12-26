"""Pure filtering and sorting for the candidate-review workflow."""
from __future__ import annotations

from typing import Any


def _value(candidate: Any, field: str, default: Any = None) -> Any:
    if isinstance(candidate, dict):
        return candidate.get(field, default)
    return getattr(candidate, field, default)


def _duration(candidate: Any) -> float:
    try:
        return max(0.0, float(_value(candidate, "end_time", 0.0)) - float(_value(candidate, "start_time", 0.0)))
    except (TypeError, ValueError):
        return 0.0


def _has_editorial_evidence(candidate: Any) -> bool:
    for field in ("opening_evidence", "setup_evidence", "payoff_evidence"):
        value = str(_value(candidate, field, "") or "").strip().casefold()
        if value and value not in {"not provided", "unknown", "unavailable", "none"}:
            return True
    return False


def filter_sort_review_candidates(
    segments: list[Any],
    *,
    story_filter: str = "All candidates",
    duration_filter: str = "All durations",
    content_type_filter: str = "All content types",
    sort_by: str = "Source order",
) -> list[tuple[int, Any]]:
    """Return (stable 1-based source-list index, segment) rows for review.

    This keeps Streamlit widget/cache keys stable when visible rows are filtered
    or sorted. Filtering affects visibility only; callers decide how hidden
    candidates are treated in a render action.
    """
    rows = list(enumerate(segments, start=1))
    if story_filter == "Likely complete story":
        rows = [(idx, item) for idx, item in rows if bool(_value(item, "story_complete", False))]
    elif story_filter == "Needs story review":
        rows = [(idx, item) for idx, item in rows if not bool(_value(item, "story_complete", False))]
    elif story_filter == "Has editorial evidence":
        rows = [(idx, item) for idx, item in rows if _has_editorial_evidence(item)]
    elif story_filter == "Missing editorial evidence":
        rows = [(idx, item) for idx, item in rows if not _has_editorial_evidence(item)]

    def duration_matches(candidate: Any) -> bool:
        duration = _duration(candidate)
        if duration_filter == "Under 15s":
            return duration < 15.0
        if duration_filter == "15–30s":
            return 15.0 <= duration < 30.0
        if duration_filter == "30–60s":
            return 30.0 <= duration < 60.0
        if duration_filter == "60s or longer":
            return duration >= 60.0
        return True

    rows = [(idx, item) for idx, item in rows if duration_matches(item)]
    if content_type_filter and content_type_filter != "All content types":
        target = content_type_filter.strip().casefold()
        rows = [
            (idx, item) for idx, item in rows
            if str(_value(item, "content_type", "other") or "other").strip().casefold() == target
        ]

    if sort_by == "Highest editorial potential":
        rows.sort(key=lambda row: float(_value(row[1], "virality_score", 0) or 0), reverse=True)
    elif sort_by == "Longest first":
        rows.sort(key=lambda row: _duration(row[1]), reverse=True)
    elif sort_by == "Earliest source time":
        rows.sort(key=lambda row: float(_value(row[1], "start_time", 0.0) or 0.0))
    return rows
