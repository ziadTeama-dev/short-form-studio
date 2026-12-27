"""Conservative story-integrity checks and reversible transcript-boundary repairs.

This module deliberately distinguishes deterministic boundary evidence from semantic
story understanding. It can repair timestamp cuts that split known transcript cues,
but it cannot prove a joke, argument, or visual sequence is narratively complete.
Semantic completeness remains an explicit model estimate and uncertain cases are
marked REVIEW rather than silently described as verified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Iterable

_TERMINAL = re.compile(r"[.!?؟۔…！？｡。][\"'’”»›)\]}）】〕〗〙〛]*\s*$")
_OPENING_CONTINUATIONS = {
    # Common English continuation markers. These are review heuristics, not language ID.
    "and", "but", "because", "so", "which", "that", "then", "therefore",
    "although", "though", "while", "when", "where", "who", "whose", "with",
    "without", "until", "unless", "if", "as", "or", "yet",
    # Common Arabic / Egyptian Arabic continuation markers.
    "و", "ف", "بس", "لأن", "لان", "عشان", "اللي", "الذي", "التي", "وبعدين",
    "فبالتالي", "لكن", "لكنّ", "علشان", "لما", "ثم",
}
_CONTINUATION_ENDINGS = {
    "and", "but", "because", "so", "which", "that", "although", "though",
    "while", "if", "when", "where", "or", "with", "to", "of", "for",
    "و", "ف", "بس", "لأن", "لان", "عشان", "اللي", "علشان", "لما",
}
_GENERIC_EVIDENCE = {"", "not provided", "unknown", "unavailable", "none", "n/a"}


@dataclass(frozen=True)
class TranscriptCue:
    start: float
    end: float
    text: str


@dataclass
class BoundaryRepairReport:
    original_start: float
    original_end: float
    repaired_start: float
    repaired_end: float
    decision: str = "KEEP"
    issues: list[str] = field(default_factory=list)
    repair_actions: list[str] = field(default_factory=list)
    evidence_notes: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return abs(self.original_start - self.repaired_start) > 0.01 or abs(self.original_end - self.repaired_end) > 0.01

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_start": round(self.original_start, 3),
            "original_end": round(self.original_end, 3),
            "repaired_start": round(self.repaired_start, 3),
            "repaired_end": round(self.repaired_end, 3),
            "decision": self.decision,
            "issues": list(self.issues),
            "repair_actions": list(self.repair_actions),
            "evidence_notes": list(self.evidence_notes),
            "reversible": True,
        }


def _finite_float(value: Any, default: float | None = None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def normalize_transcript(transcript: Iterable[dict[str, Any]] | None, duration: float) -> list[TranscriptCue]:
    """Validate and sort source-time cues, ignoring malformed timestamps safely."""
    max_duration = max(0.0, float(duration))
    cues: list[TranscriptCue] = []
    for row in transcript or []:
        if not isinstance(row, dict):
            continue
        start = _finite_float(row.get("start"))
        cue_duration = _finite_float(row.get("duration"))
        text = str(row.get("text", "") or "").strip()
        if start is None or cue_duration is None or cue_duration <= 0 or not text:
            continue
        start = min(max_duration, max(0.0, start))
        end = min(max_duration, max(start, start + cue_duration))
        if end - start >= 0.02:
            cues.append(TranscriptCue(start, end, text))
    return sorted(cues, key=lambda c: (c.start, c.end))


def _is_terminal(text: str) -> bool:
    return bool(_TERMINAL.search(str(text or "").strip()))


def _first_token(text: str) -> str:
    match = re.search(r"[\w\u0600-\u08ff]+", str(text or "").casefold(), flags=re.UNICODE)
    return match.group(0) if match else ""


def _last_token(text: str) -> str:
    matches = re.findall(r"[\w\u0600-\u08ff]+", str(text or "").casefold(), flags=re.UNICODE)
    return matches[-1] if matches else ""


def _unique_append(target: list[str], value: str) -> None:
    if value not in target:
        target.append(value)


def _component_reported_missing(field_name: str, value: Any) -> bool:
    """Detect explicit contradictions in setup/payoff evidence without guessing semantics."""
    text = str(value or "").casefold().strip()
    if not text or text in _GENERIC_EVIDENCE:
        return False
    explicit_absence = (
        "not present", "missing", "absent", "not included", "no payoff",
        "no setup", "setup missing", "payoff missing", "setup absent",
        "payoff absent", "غير موجود", "مش موجود", "مفيش", "مفقود", "غير متوفر",
    )
    if any(marker in text for marker in explicit_absence):
        return True
    # Only use very narrow direct phrases so a generic "no" elsewhere in a note
    # cannot cause a false rejection.
    if field_name == "payoff" and re.search(r"\b(no|without)\s+(actual\s+)?(payoff|conclusion|answer|reveal)\b", text):
        return True
    if field_name == "setup" and re.search(r"\b(no|without)\s+(necessary\s+)?(setup|context)\b", text):
        return True
    return False


def repair_story_boundaries(
    start_time: float,
    end_time: float,
    transcript: list[dict[str, Any]] | None,
    source_duration: float,
    *,
    max_duration: float = 90.0,
    min_duration: float = 8.0,
    max_start_expansion: float = 2.5,
    max_end_expansion: float = 3.0,
    original_start_time: float | None = None,
    original_end_time: float | None = None,
    story_complete: bool = True,
    story_completeness_score: int = 100,
    opening_evidence: str = "Not provided",
    setup_evidence: str = "Not provided",
    payoff_evidence: str = "Not provided",
) -> BoundaryRepairReport:
    """Repair only small, transcript-supported cuts and emit explainable diagnostics.

    The source timestamps are immutable; the returned report retains original and
    repaired boundaries so any automatic repair can be reversed exactly.
    """
    duration = max(0.0, _finite_float(source_duration, 0.0) or 0.0)
    given_start = _finite_float(start_time, 0.0) or 0.0
    given_end = _finite_float(end_time, given_start) or given_start
    orig_start = _finite_float(original_start_time, given_start)
    orig_end = _finite_float(original_end_time, given_end)
    orig_start = max(0.0, min(duration, orig_start if orig_start is not None else given_start))
    orig_end = max(orig_start, min(duration, orig_end if orig_end is not None else given_end))
    start = max(0.0, min(duration, given_start))
    end = max(start, min(duration, given_end))
    start = min(start, max(0.0, duration - min_duration)) if duration >= min_duration else start
    issues: list[str] = []
    actions: list[str] = []
    notes: list[str] = []
    cues = normalize_transcript(transcript, duration)

    # The semantic hard gate is not replaced by heuristics.
    try:
        story_score = int(story_completeness_score)
    except (TypeError, ValueError):
        story_score = 0
    if not story_complete or story_score < 80:
        issues.append("ai_story_completeness_below_threshold")
        notes.append(f"Model estimate: story_complete={bool(story_complete)}, completeness_score={story_score}/100.")
        decision = "REJECT"
    else:
        decision = "KEEP"
        notes.append(f"Model estimate: story_complete=True, completeness_score={story_score}/100; this is not a human-validated label.")

    if story_complete and story_score >= 80:
        explicitly_missing = []
        if _component_reported_missing("setup", setup_evidence):
            explicitly_missing.append("setup")
        if _component_reported_missing("payoff", payoff_evidence):
            explicitly_missing.append("payoff")
        if explicitly_missing:
            issues.append("required_story_component_reported_missing")
            notes.append("AI evidence explicitly reports a missing story component: " + ", ".join(explicitly_missing) + ".")
            decision = "REJECT"
        missing_fields = [
            name for name, value in (("opening", opening_evidence), ("setup", setup_evidence), ("payoff", payoff_evidence))
            if str(value or "").strip().casefold() in _GENERIC_EVIDENCE
        ]
        if missing_fields and decision != "REJECT":
            _unique_append(issues, "story_evidence_fields_unavailable")
            notes.append("The following source-evidence fields are missing or unverified: " + ", ".join(missing_fields) + ".")
            decision = "REVIEW"

    if end <= start:
        issues.append("invalid_or_empty_interval")
        return BoundaryRepairReport(orig_start, orig_end, start, end, "REJECT", issues, actions, notes)

    if not cues:
        _unique_append(issues, "transcript_unavailable_boundary_checks_limited")
        evidence_values = (opening_evidence, setup_evidence, payoff_evidence)
        evidence_count = sum(str(value or "").strip().casefold() not in _GENERIC_EVIDENCE for value in evidence_values)
        if evidence_count < 2 and decision != "REJECT":
            decision = "REVIEW"
        notes.append("No usable timestamped transcript; boundary integrity could not be independently checked from speech.")
    else:
        # Repair if the boundary slices through a known timestamped cue.
        containing_start = next((cue for cue in cues if cue.start + 0.02 < start < cue.end - 0.02), None)
        if containing_start:
            amount = start - containing_start.start
            if amount <= max_start_expansion and end - containing_start.start <= max_duration:
                start = containing_start.start
                actions.append(f"Expanded start to transcript cue boundary at {start:.2f}s to preserve: {containing_start.text[:90]}")
            else:
                _unique_append(issues, "start_splits_transcript_cue_beyond_repair_budget")
                notes.append(f"The cut starts {amount:.2f}s into a source transcript cue; automatic expansion budget is {max_start_expansion:.2f}s.")

        containing_end = next((cue for cue in cues if cue.start + 0.02 < end < cue.end - 0.02), None)
        if containing_end:
            amount = containing_end.end - end
            if amount <= max_end_expansion and containing_end.end - start <= max_duration:
                end = containing_end.end
                actions.append(f"Expanded end to transcript cue boundary at {end:.2f}s to preserve: {containing_end.text[:90]}")
            else:
                _unique_append(issues, "end_splits_transcript_cue_beyond_repair_budget")
                notes.append(f"The cut ends {amount:.2f}s before a source transcript cue ends; automatic expansion budget is {max_end_expansion:.2f}s.")

        # If the opening begins with a connector/continuation, restore one nearby
        # preceding cue only when its timing is close and the resulting clip remains bounded.
        first_cue = next((cue for cue in cues if cue.end > start and cue.start < end), None)
        if first_cue and first_cue.start >= start - 0.05:
            token = _first_token(first_cue.text)
            prev_cue = next((cue for cue in reversed(cues) if cue.end <= first_cue.start + 0.02 and cue.start < first_cue.start), None)
            if token in _OPENING_CONTINUATIONS:
                gap = first_cue.start - prev_cue.end if prev_cue else math.inf
                if prev_cue and 0 <= gap <= 0.65 and start - prev_cue.start <= max_start_expansion and end - prev_cue.start <= max_duration:
                    start = min(start, prev_cue.start)
                    actions.append(f"Included preceding cue at {prev_cue.start:.2f}s because the clip began with continuation word '{token}'.")
                else:
                    _unique_append(issues, "opening_may_be_mid_thought")
                    notes.append("The first transcript cue starts with a continuation marker and no safe, nearby prior cue was available.")

        # A nearby following cue is only included if text supplies a continuation
        # signal; do not expand just because there is more speech after the clip.
        overlapping = [cue for cue in cues if cue.end > start and cue.start < end]
        last_cue = overlapping[-1] if overlapping else None
        next_cue = next((cue for cue in cues if cue.start >= end - 0.02 and (last_cue is None or cue.start >= last_cue.start + 0.02)), None)
        if last_cue and next_cue and next_cue.start >= end - 0.02:
            gap = max(0.0, next_cue.start - end)
            last_token = _last_token(last_cue.text)
            next_token = _first_token(next_cue.text)
            continuation = (not _is_terminal(last_cue.text) and (last_token in _CONTINUATION_ENDINGS or next_token in _OPENING_CONTINUATIONS))
            added_duration = next_cue.end - end
            if continuation and gap <= 0.65 and added_duration <= max_end_expansion and next_cue.end - start <= max_duration:
                end = next_cue.end
                actions.append(f"Included following cue through {end:.2f}s because adjacent transcript text indicates continuation.")
            elif continuation:
                _unique_append(issues, "ending_may_be_mid_thought")
                notes.append("Adjacent transcript words suggest a continuation, but a safe bounded repair was not possible.")
            elif not _is_terminal(last_cue.text) and gap <= 0.35:
                _unique_append(issues, "ending_completeness_uncertain")
                notes.append("The last in-clip transcript cue lacks terminal punctuation and another cue follows immediately; punctuation alone cannot prove incompleteness.")

    # Keep the ending where possible and trim excess leading material if over cap.
    if end - start > max_duration:
        desired_start = max(0.0, end - max_duration)
        aligned_start = next((cue.start for cue in cues if desired_start <= cue.start < end), desired_start)
        start = max(desired_start, aligned_start)
        actions.append(f"Trimmed leading context to enforce the {max_duration:.0f}s clip-duration ceiling; ending preserved.")
        _unique_append(issues, "duration_cap_trimmed_leading_context")
        notes.append("Duration enforcement may remove setup; re-check story context before publishing.")

    # A clip shorter than the minimum may be left short when source evidence itself
    # is short; do not pad with unrelated material. Flag for human judgement instead.
    if end - start < min_duration:
        _unique_append(issues, "clip_below_minimum_duration")
        notes.append(f"Repaired interval is {end - start:.2f}s, below configured minimum {min_duration:.2f}s; reject rather than silently padding with unrelated material.")
        decision = "REJECT"

    if issues and decision != "REJECT":
        decision = "REVIEW"

    start = round(max(0.0, min(duration, start)), 2)
    end = round(max(start, min(duration, end)), 2)
    return BoundaryRepairReport(orig_start, orig_end, start, end, decision, issues, actions, notes)
