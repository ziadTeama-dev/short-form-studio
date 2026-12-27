"""Local candidate generation for short-form clip discovery."""
from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter

from .embeddings import HashEmbeddingProvider, SentenceTransformerProvider, cosine_similarity
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class Candidate:
    candidate_id: int
    start_time: float
    end_time: float
    text: str
    hook_hint: float
    density_hint: float
    semantic_fingerprint: tuple[str, ...] = ()
    # ``scene_change_proxy`` identifies a visual-discovery window, not a
    # claim that the scene change itself is funny/emotional/important.
    source_type: str = "transcript"
    signal_features: tuple[tuple[str, float], ...] = ()
    # Evidence notes are timestamped measurements or explicitly unverified proxies.
    event_evidence: tuple[str, ...] = ()


def _clean(text: str) -> str:
    text = str(text).replace("|", " ").replace("\\", " ")
    return re.sub(r"\s+", " ", text).strip()


_SENTENCE_TERMINATORS = frozenset(".!?؟۔…！？｡。")
_CLOSING_PUNCTUATION = frozenset("\"'’”»›)]}）】〕〗〙〛」』〉》")
_TITLE_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st"})
_CONTEXT_ABBREVIATIONS = frozenset({"etc", "e.g", "i.e", "vs", "approx", "fig", "no", "inc", "ltd", "u.s", "u.k"})
_ENGLISH_FUNCTION_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "so", "as", "at", "by", "for", "from", "in", "into", "of", "on", "onto", "to", "with", "without", "about", "after", "before", "during", "between", "through", "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has", "had", "having", "can", "could", "will", "would", "should", "may", "might", "must", "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours", "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs", "this", "that", "these", "those", "who", "what", "when", "where", "why", "how", "which", "there", "here", "not", "no", "yes", "just", "very", "really", "quite", "also", "too", "again", "because", "while", "up", "down", "out", "off", "over", "under", "all", "any", "some", "most", "more", "much", "many", "such", "like", "know", "thing", "things", "happened", "happen"
})
_ARABIC_FUNCTION_WORDS = frozenset({
    "في", "من", "على", "الى", "إلى", "عن", "مع", "و", "او", "أو", "ثم", "لكن", "بس", "كان", "كانت", "كانوا", "يكون", "تكون", "هو", "هي", "هم", "هن", "احنا", "إحنا", "انا", "أنا", "انت", "أنت", "انتي", "أنتي", "انتوا", "اللي", "الذي", "التي", "ده", "دي", "دا", "دول", "هذا", "هذه", "ذلك", "تلك", "هناك", "هنا", "كده", "كذا", "يعني", "جدا", "جداً", "مش", "ما", "لا", "لم", "لن", "لما", "لأن", "لان", "منه", "منها", "عليه", "عليها", "بعد", "قبل", "كل", "أي", "اي", "إيه", "ايه", "ليه", "ازاي", "إزاي"
})


def _ends_sentence(text: str, next_text: str = "") -> bool:
    """Recognize sentence endings across scripts and protect common abbreviations.

    This is a deterministic lightweight segmenter, not a full linguistic parser.
    It recognizes Arabic/full-width punctuation, and avoids treating common
    abbreviations, initials, or a split decimal as a sentence boundary.
    """
    candidate = str(text or "").rstrip()
    while candidate and candidate[-1] in _CLOSING_PUNCTUATION:
        candidate = candidate[:-1].rstrip()
    if not candidate or candidate[-1] not in _SENTENCE_TERMINATORS:
        return False
    if candidate[-1] != ".":
        return True

    if re.search(r"\d\.$", candidate) and re.match(r"^\s*\d", next_text or ""):
        return False
    # One to four Latin initials, e.g. "A." and "J.R.".
    if re.search(r"(?:^|\s)(?:[A-Z]\.){1,4}$", candidate):
        return False
    match = re.search(r"([\w]+(?:\.[\w]+)*)\.$", candidate, flags=re.UNICODE)
    token = match.group(1).casefold() if match else ""
    if token in _TITLE_ABBREVIATIONS:
        return False
    if token in _CONTEXT_ABBREVIATIONS:
        first = (next_text or "").lstrip()[:1]
        # Some ambiguous forms ("etc.", "vs.") can close a sentence when
        # the next cue visibly starts a new capitalized clause.
        return bool(first and first.isupper() and token in {"etc", "vs", "fig", "no"})
    return True


def build_units(transcript: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    """Group timestamped cues into Unicode-aware speech units.

    Clear terminal punctuation is preferred. Short Arabic/mixed-script
    sentences can flush after two words while the existing English threshold
    stays unchanged; punctuation-poor ASR still flushes at 8.5 seconds.
    """
    cues: list[tuple[float, float, str]] = []
    for entry in transcript:
        try:
            start = max(0.0, float(entry.get("start", 0.0)))
            dur = max(0.15, float(entry.get("duration", 1.2)))
        except (TypeError, ValueError):
            continue
        text = _clean(entry.get("text", ""))
        if text:
            cues.append((start, start + dur, text))
    if not cues:
        return []

    units: list[tuple[float, float, str]] = []
    buffer_text: list[str] = []
    buffer_start: float | None = None
    buffer_end: float | None = None
    for index, (start, end, text) in enumerate(cues):
        if buffer_start is None:
            buffer_start = start
        buffer_end = end
        buffer_text.append(text)
        joined = " ".join(buffer_text)
        next_text = cues[index + 1][2] if index + 1 < len(cues) else ""
        word_count = len(re.findall(r"[^\W_]+", joined, flags=re.UNICODE))
        short_question = bool(re.search(r"[?؟!！？]\s*[\"'’”»)]*$", text)) and word_count >= 2
        contains_arabic = any("\u0600" <= char <= "\u08ff" for char in joined)
        min_sentence_words = 2 if contains_arabic else 6
        should_flush = (_ends_sentence(text, next_text) and word_count >= min_sentence_words) or short_question
        too_long = buffer_end - buffer_start >= 8.5
        if should_flush or too_long:
            units.append((buffer_start, buffer_end, joined))
            buffer_text = []
            buffer_start = None
            buffer_end = None

    if buffer_text and buffer_start is not None and buffer_end is not None:
        units.append((buffer_start, buffer_end, " ".join(buffer_text)))
    return units

def _fingerprint(text: str, size: int = 4) -> tuple[str, ...]:
    tokens = [t.lower() for t in re.findall(r"[\w']+", text) if len(t) > 2]
    if len(tokens) <= size:
        return tuple(tokens)
    counts = Counter(tokens)
    return tuple(token for token, _ in counts.most_common(8))


def _score_features(text: str, duration: float) -> dict[str, float]:
    """Expose inspectable, language-neutral prefilter features.

    These are deliberately cheap prefilter signals, not semantic judgements.
    No language-specific hook vocabulary is used, so Arabic, English, mixed
    scripts, and punctuation-poor ASR are not silently ranked by translation.
    """
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    duration = max(1.0, float(duration))
    density = min(1.0, len(words) / max(1.0, duration * 1.8))
    question = 0.28 if any(mark in text for mark in ("?", "؟")) else 0.0
    exclamation = 0.10 if any(mark in text for mark in ("!", "！")) else 0.0
    number = 0.12 if re.search(r"\d", text) else 0.0
    quote_or_ellipsis = 0.06 if any(mark in text for mark in ('"', "'", "…", "...")) else 0.0
    # Small lexical-diversity hint helps separate varied speech from repeated
    # ASR fragments, without assuming the transcript language.
    lowered = [word.casefold() for word in words]
    diversity = min(0.12, (len(set(lowered)) / max(1, len(lowered))) * 0.12)
    return {
        "question_punctuation": question,
        "exclamation_punctuation": exclamation,
        "numeric_signal": number,
        "quote_or_ellipsis": quote_or_ellipsis,
        "lexical_diversity": diversity,
        "word_density": density,
        "hook_hint": min(1.0, question + exclamation + number + quote_or_ellipsis + diversity),
    }


def _score_hint(text: str, duration: float) -> tuple[float, float]:
    """Compatibility wrapper returning hook and density signals."""
    features = _score_features(text, duration)
    return features["hook_hint"], features["word_density"]


def candidate_script_bucket(text: str, source_type: str = "transcript") -> str:
    """Coarsely classify script mix for balanced sampling, not language ID."""
    if source_type != "transcript" and (
        not text.strip() or "VISUAL-ONLY" in text.upper() or "VISUAL-MOTION-ONLY" in text.upper()
    ):
        # Placeholder wording is metadata, not evidence that the source uses
        # Latin script. Do not let it consume the English-language quota.
        return "visual_only"
    arabic = latin = other = 0
    for char in text:
        code = ord(char)
        if 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F or 0x08A0 <= code <= 0x08FF:
            arabic += 1
        elif ("a" <= char.lower() <= "z"):
            latin += 1
        elif char.isalpha():
            other += 1
    active = sum(value > 0 for value in (arabic, latin, other))
    if active > 1:
        return "mixed_script"
    if arabic:
        return "arabic_script"
    if latin:
        return "latin_script"
    if other:
        return "other_script"
    return "visual_only" if source_type != "transcript" else "no_script"


def generate_scene_candidates(
    transcript: list[dict[str, Any]],
    video_duration: float,
    shot_boundaries: list[float] | None,
    *,
    start_candidate_id: int = 1,
    max_candidates: int = 12,
    max_duration: float = 90.0,
) -> list[Candidate]:
    """Create conservative candidate windows around detected scene changes.

    A scene cut is only a salience proxy. The generated wording explicitly
    labels transcript-empty windows as unverified visual evidence; this is not
    an emotion, action, cheer, or laughter detector.
    """
    duration = max(0.0, float(video_duration))
    if duration < 6 or not shot_boundaries or max_candidates <= 0:
        return []
    cuts = sorted({float(value) for value in shot_boundaries if 0 < float(value) < duration})
    chosen_cuts: list[float] = []
    for cut in cuts:
        if not chosen_cuts or cut - chosen_cuts[-1] >= 8.0:
            chosen_cuts.append(cut)
    out: list[Candidate] = []
    min_window = 6.0
    preferred_window = min(18.0, max_duration, duration)
    for cut in chosen_cuts[:max_candidates]:
        start = max(0.0, min(cut - 8.0, duration - preferred_window))
        end = min(duration, start + preferred_window)
        if end - start < min_window:
            continue
        nearby_text = [
            str(entry.get("text", "")).strip()
            for entry in transcript
            if str(entry.get("text", "")).strip()
            and _entry_overlaps(entry, start, end)
        ]
        if nearby_text:
            text = " ".join(nearby_text)
        else:
            text = (
                f"[VISUAL-ONLY SCENE-CHANGE WINDOW near {cut:.2f}s; "
                "no transcript text available; visual meaning unverified]"
            )
        signal_features = _score_features(text if nearby_text else "", end - start)
        out.append(Candidate(
            candidate_id=start_candidate_id + len(out),
            start_time=round(start, 2),
            end_time=round(end, 2),
            text=text,
            hook_hint=signal_features["hook_hint"],
            density_hint=signal_features["word_density"],
            semantic_fingerprint=_fingerprint(" ".join(nearby_text)),
            source_type="scene_change_proxy",
            signal_features=tuple(sorted(signal_features.items())),
        ))
    return out



def _validated_signal_events(signal_events: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Validate source-timestamped audio/visual signal records, not semantics."""
    valid: list[dict[str, Any]] = []
    allowed_by_provenance = {
        "signal_heuristic": {"energy_spike", "energy_drop", "near_silence"},
        "visual_signal_heuristic": {"motion_spike"},
    }
    for event in signal_events or []:
        if not isinstance(event, dict):
            continue
        provenance = str(event.get("provenance", ""))
        allowed_types = allowed_by_provenance.get(provenance, set())
        try:
            start = max(0.0, float(event["start_time"]))
            end = max(start, float(event["end_time"]))
            confidence = max(0.0, min(1.0, float(event.get("confidence", 0.0))))
        except (KeyError, TypeError, ValueError):
            continue
        event_type = str(event.get("event_type", ""))
        if event_type not in allowed_types or end <= start:
            continue
        valid.append({**event, "start_time": start, "end_time": end, "confidence": confidence})
    return sorted(valid, key=lambda event: event["start_time"])


def _validated_audio_events(audio_events: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Backward-compatible audio-only validator."""
    return [event for event in _validated_signal_events(audio_events)
            if event.get("provenance") == "signal_heuristic"]


def _signal_evidence_for_window(
    start: float, end: float, signal_events: list[dict[str, Any]], *, limit: int = 4,
) -> tuple[str, ...]:
    notes: list[str] = []
    for event in signal_events:
        if float(event["end_time"]) <= start or float(event["start_time"]) >= end:
            continue
        features = event.get("features", {}) if isinstance(event.get("features"), dict) else {}
        extra = ""
        if "delta_db" in features:
            extra = f", energy_delta={float(features['delta_db']):.1f}dB"
        if "mean_flow_magnitude" in features:
            extra += f", mean_flow={float(features['mean_flow_magnitude']):.2f}"
        notes.append(
            f"{event['event_type']} at {float(event['start_time']):.2f}-"
            f"{float(event['end_time']):.2f}s (heuristic_strength={float(event['confidence']):.2f}"
            f"{extra}; provenance={event.get('provenance', 'unknown')}; semantic_cause=unknown)"
        )
        if len(notes) >= max(1, int(limit)):
            break
    return tuple(notes)


def _audio_evidence_for_window(
    start: float, end: float, audio_events: list[dict[str, Any]], *, limit: int = 4,
) -> tuple[str, ...]:
    """Backward-compatible name retained for audio-only callers."""
    return _signal_evidence_for_window(start, end, audio_events, limit=limit)


def generate_audio_event_candidates(
    transcript: list[dict[str, Any]],
    audio_events: list[dict[str, Any]] | None,
    video_duration: float,
    *,
    start_candidate_id: int = 1,
    max_candidates: int = 8,
    max_duration: float = 90.0,
) -> list[Candidate]:
    """Create bounded windows around acoustic changes without semantic labels."""
    duration = max(0.0, float(video_duration))
    if duration < 6.0 or max_candidates <= 0:
        return []
    events = [event for event in _validated_audio_events(audio_events)
              if event["event_type"] in {"energy_spike", "energy_drop"}
              and float(event["confidence"]) >= 0.45]
    ranked = sorted(events, key=lambda event: (float(event["confidence"]), event["event_type"] == "energy_spike"), reverse=True)
    chosen: list[dict[str, Any]] = []
    for event in ranked:
        midpoint = (float(event["start_time"]) + float(event["end_time"])) / 2.0
        if any(abs(midpoint - (float(kept["start_time"]) + float(kept["end_time"])) / 2.0) < 7.0 for kept in chosen):
            continue
        chosen.append(event)
        if len(chosen) >= min(8, max_candidates):
            break
    out: list[Candidate] = []
    preferred_window = min(18.0, max(6.0, float(max_duration)), duration)
    for event in sorted(chosen, key=lambda item: float(item["start_time"])):
        center = (float(event["start_time"]) + float(event["end_time"])) / 2.0
        start = max(0.0, min(center - preferred_window * 0.40, duration - preferred_window))
        end = min(duration, start + preferred_window)
        if end - start < 6.0:
            continue
        nearby_text = [
            str(entry.get("text", "")).strip() for entry in transcript
            if str(entry.get("text", "")).strip() and _entry_overlaps(entry, start, end)
        ]
        text = " ".join(nearby_text) if nearby_text else (
            f"[AUDIO-SIGNAL-ONLY WINDOW near {center:.2f}s; acoustic energy change detected; "
            "visual meaning and semantic cause unverified]"
        )
        evidence = _signal_evidence_for_window(start, end, [event])
        signal_features = _score_features(" ".join(nearby_text), end - start)
        signal_features["audio_event_strength"] = float(event["confidence"])
        signal_features["audio_energy_spike"] = 1.0 if event["event_type"] == "energy_spike" else 0.0
        out.append(Candidate(
            candidate_id=start_candidate_id + len(out),
            start_time=round(start, 2), end_time=round(end, 2), text=text,
            hook_hint=signal_features["hook_hint"], density_hint=signal_features["word_density"],
            semantic_fingerprint=_fingerprint(" ".join(nearby_text)),
            source_type="audio_event_proxy",
            signal_features=tuple(sorted(signal_features.items())),
            event_evidence=evidence,
        ))
    return out


def generate_visual_event_candidates(
    transcript: list[dict[str, Any]],
    visual_events: list[dict[str, Any]] | None,
    video_duration: float,
    *,
    start_candidate_id: int = 1,
    max_candidates: int = 8,
    max_duration: float = 90.0,
) -> list[Candidate]:
    """Create bounded discovery windows near optical-flow spikes, not action labels."""
    duration = max(0.0, float(video_duration))
    if duration < 6.0 or max_candidates <= 0:
        return []
    events = [event for event in _validated_signal_events(visual_events)
              if event["provenance"] == "visual_signal_heuristic"
              and event["event_type"] == "motion_spike" and float(event["confidence"]) >= 0.45]
    ranked = sorted(events, key=lambda event: float(event["confidence"]), reverse=True)
    chosen: list[dict[str, Any]] = []
    for event in ranked:
        midpoint = (float(event["start_time"]) + float(event["end_time"])) / 2.0
        if any(abs(midpoint - (float(kept["start_time"]) + float(kept["end_time"])) / 2.0) < 7.0 for kept in chosen):
            continue
        chosen.append(event)
        if len(chosen) >= min(8, max_candidates):
            break
    out: list[Candidate] = []
    preferred_window = min(18.0, max(6.0, float(max_duration)), duration)
    for event in sorted(chosen, key=lambda item: float(item["start_time"])):
        center = (float(event["start_time"]) + float(event["end_time"])) / 2.0
        start = max(0.0, min(center - preferred_window * 0.40, duration - preferred_window))
        end = min(duration, start + preferred_window)
        if end - start < 6.0:
            continue
        nearby_text = [
            str(entry.get("text", "")).strip() for entry in transcript
            if str(entry.get("text", "")).strip() and _entry_overlaps(entry, start, end)
        ]
        text = " ".join(nearby_text) if nearby_text else (
            f"[VISUAL-MOTION-ONLY WINDOW near {center:.2f}s; elevated optical-flow magnitude; "
            "cause/action/interactions unverified]"
        )
        evidence = _signal_evidence_for_window(start, end, [event])
        features = _score_features(" ".join(nearby_text), end - start)
        features["visual_motion_strength"] = float(event["confidence"])
        features["visual_motion_event_count"] = 1.0
        out.append(Candidate(
            candidate_id=start_candidate_id + len(out),
            start_time=round(start, 2), end_time=round(end, 2), text=text,
            hook_hint=features["hook_hint"], density_hint=features["word_density"],
            semantic_fingerprint=_fingerprint(" ".join(nearby_text)),
            source_type="visual_motion_proxy",
            signal_features=tuple(sorted(features.items())),
            event_evidence=evidence,
        ))
    return out


def _attach_signal_evidence(candidates: list[Candidate], signal_events: list[dict[str, Any]]) -> list[Candidate]:
    """Fuse overlapping audio/visual measurements into existing candidates."""
    fused: list[Candidate] = []
    for candidate in candidates:
        evidence = _signal_evidence_for_window(candidate.start_time, candidate.end_time, signal_events)
        if not evidence:
            fused.append(candidate)
            continue
        features = dict(candidate.signal_features)
        relevant = [event for event in signal_events if float(event["end_time"]) > candidate.start_time and float(event["start_time"]) < candidate.end_time]
        audio_relevant = [event for event in relevant if event.get("provenance") == "signal_heuristic"]
        visual_relevant = [event for event in relevant if event.get("provenance") == "visual_signal_heuristic"]
        if audio_relevant:
            spikes = [event for event in audio_relevant if event["event_type"] == "energy_spike"]
            features["audio_event_count"] = float(len(audio_relevant))
            features["audio_energy_spike_count"] = float(len(spikes))
            features["audio_event_strength"] = max(float(event["confidence"]) for event in audio_relevant)
        if visual_relevant:
            features["visual_motion_event_count"] = float(len(visual_relevant))
            features["visual_motion_strength"] = max(float(event["confidence"]) for event in visual_relevant)
        fused.append(replace(
            candidate,
            signal_features=tuple(sorted(features.items())),
            event_evidence=tuple(dict.fromkeys((*candidate.event_evidence, *evidence))),
        ))
    return fused

def _entry_overlaps(entry: dict[str, Any], start: float, end: float) -> bool:
    try:
        cue_start = float(entry.get("start", 0.0))
        cue_end = cue_start + max(0.15, float(entry.get("duration", 1.2)))
        return cue_end > start and cue_start < end
    except (TypeError, ValueError):
        return False



def _embedding_vectors_for_candidates(candidates: list[Candidate]) -> list[list[float]]:
    """Compute one vector per candidate, with a safe optional-model fallback.

    The default hash provider creates lexical/character fingerprints; it is not
    a semantic embedding model. A multilingual sentence model is opt-in through
    environment variables and only loads cached model files unless downloading
    is explicitly enabled. Vectors remain scoped to this candidate-generation
    call, which prevents repeated embedding work within the diversity filter.
    """
    provider_name = os.getenv("CLIP_STUDIO_EMBEDDING_PROVIDER", "hash").strip().casefold()
    provider = HashEmbeddingProvider(dimensions=192)
    if provider_name in {"sentence-transformers", "sentence_transformers", "multilingual"}:
        model_name = os.getenv(
            "CLIP_STUDIO_EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ).strip() or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        allow_download = os.getenv("CLIP_STUDIO_ALLOW_EMBEDDING_DOWNLOAD", "false").strip().casefold() in {
            "1", "true", "yes", "on",
        }
        provider = SentenceTransformerProvider(model_name=model_name, allow_download=allow_download)
    try:
        vectors = provider.embed([candidate.text for candidate in candidates])
        if len(vectors) != len(candidates):
            raise ValueError("Embedding provider returned an unexpected vector count.")
        if len({len(vector) for vector in vectors}) > 1:
            raise ValueError("Embedding provider returned inconsistent vector dimensions.")
        return vectors
    except Exception as exc:
        if isinstance(provider, HashEmbeddingProvider):
            logging.getLogger(__name__).debug("Lexical fingerprint calculation failed: %s", exc)
            return [[] for _ in candidates]
        logging.getLogger(__name__).warning(
            "Optional multilingual embeddings unavailable; using deterministic lexical/character fingerprints for this job (%s).",
            exc,
        )
        try:
            return HashEmbeddingProvider(dimensions=192).embed([candidate.text for candidate in candidates])
        except Exception:
            return [[] for _ in candidates]

def _informative_tokens(text: str) -> set[str]:
    """Return content words used to distinguish repeated text from shared topics."""
    tokens = HashEmbeddingProvider._tokens(text)
    stopwords = _ENGLISH_FUNCTION_WORDS | _ARABIC_FUNCTION_WORDS
    return {
        token for token in tokens
        if token not in stopwords and not token.isnumeric() and len(token) > 2
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _is_duplicate_candidate_pair(
    candidate: Candidate,
    kept: Candidate,
    candidate_vector: list[float],
    kept_vector: list[float],
) -> bool:
    """Require interval overlap plus evidence of near-identical content.

    Topic-level embedding similarity alone is deliberately insufficient. Strong
    overlap of distinctive words can identify same-language duplicates; a very
    high cosine with significant temporal overlap is reserved for likely
    cross-language equivalents where informative word overlap is naturally low.
    """
    intersection = max(0.0, min(candidate.end_time, kept.end_time) - max(candidate.start_time, kept.start_time))
    union = max(candidate.end_time, kept.end_time) - min(candidate.start_time, kept.start_time)
    temporal_overlap = intersection / union if union else 0.0
    if temporal_overlap <= 0.35:
        return False

    candidate_tokens = HashEmbeddingProvider._tokens(candidate.text)
    kept_tokens = HashEmbeddingProvider._tokens(kept.text)
    # Punctuation and case differences should not prevent identifying the same
    # transcript; however, shared function words alone are not enough.
    if candidate_tokens and candidate_tokens == kept_tokens:
        return True

    informative_similarity = _jaccard(
        _informative_tokens(candidate.text), _informative_tokens(kept.text)
    )
    if informative_similarity >= 0.82:
        return True

    vector_similarity = (
        cosine_similarity(candidate_vector, kept_vector)
        if candidate_vector and kept_vector else 0.0
    )
    if vector_similarity >= 0.92 and informative_similarity >= 0.45:
        return True
    # Conservative cross-lingual equivalent path: demand both unusually high
    # embedding similarity and strong temporal alignment. Merely discussing the
    # same topic should not meet this threshold in typical sentence embeddings.
    return vector_similarity >= 0.97 and temporal_overlap >= 0.70


def generate_candidates(
    transcript: list[dict[str, Any]],
    max_candidates: int = 70,
    min_duration: float = 10.0,
    max_duration: float = 90.0,
    video_duration: float | None = None,
    shot_boundaries: list[float] | None = None,
    audio_events: list[dict[str, Any]] | None = None,
    visual_events: list[dict[str, Any]] | None = None,
) -> list[Candidate]:
    """Generate diverse transcript, scene-change, audio, and visual proxy candidates."""
    units = build_units(transcript)

    raw: list[Candidate] = []
    cid = 1
    # Generate a wider discovery pool than the final clip constraint. Short
    # punchlines can be promoted later; final rendering still enforces the
    # configured minimum duration.
    discovery_min = min(float(min_duration), 6.0)
    for i in range(len(units)):
        start = units[i][0]
        for size in range(1, 13):
            j = i + size - 1
            if j >= len(units):
                break
            end = units[j][1]
            duration = end - start
            if duration < discovery_min:
                continue
            if duration > max_duration:
                break
            text = " ".join(u[2] for u in units[i : j + 1])
            signal_features = _score_features(text, duration)
            raw.append(Candidate(
                cid, round(start, 2), round(end, 2), text,
                signal_features["hook_hint"], signal_features["word_density"], _fingerprint(text),
                signal_features=tuple(sorted(signal_features.items())),
            ))
            cid += 1

    if video_duration is not None and shot_boundaries:
        scene_cap = max(3, min(12, max_candidates // 6)) if max_candidates >= 3 else max_candidates
        scene_candidates = generate_scene_candidates(
            transcript, video_duration, shot_boundaries,
            start_candidate_id=cid, max_candidates=scene_cap,
            max_duration=max_duration,
        )
        raw.extend(scene_candidates)
        cid += len(scene_candidates)
    if video_duration is not None and audio_events:
        audio_cap = max(2, min(8, max_candidates // 8)) if max_candidates >= 8 else max_candidates
        audio_candidates = generate_audio_event_candidates(
            transcript, audio_events, video_duration,
            start_candidate_id=cid, max_candidates=audio_cap,
            max_duration=max_duration,
        )
        raw.extend(audio_candidates)
        cid += len(audio_candidates)
    if video_duration is not None and visual_events:
        visual_cap = max(2, min(8, max_candidates // 8)) if max_candidates >= 8 else max_candidates
        raw.extend(generate_visual_event_candidates(
            transcript, visual_events, video_duration,
            start_candidate_id=cid, max_candidates=visual_cap,
            max_duration=max_duration,
        ))
    if not raw:
        return []

    validated_events = _validated_signal_events([*(audio_events or []), *(visual_events or [])])
    if validated_events:
        raw = _attach_signal_evidence(raw, validated_events)

    # Keep high-signal candidates but also preserve temporal diversity.
    # Consider the small scene-proxy quota early, otherwise empty-transcript
    # visual windows always sink to the bottom on their intentionally neutral
    # text score and can never reach the model.
    raw.sort(key=lambda c: (
        0 if c.source_type != "transcript" else 1,
        -(0.55 * c.hook_hint + 0.35 * c.density_hint + 0.10 * max(
            dict(c.signal_features).get("audio_event_strength", 0.0),
            dict(c.signal_features).get("visual_motion_strength", 0.0),
        )),
    ))
    selected: list[Candidate] = []
    # Batch once per candidate pool rather than repeatedly hashing each
    # candidate inside the O(N×K) temporal-diversity loop.
    candidate_vectors = _embedding_vectors_for_candidates(raw)
    vectors_by_id = {candidate.candidate_id: vector for candidate, vector in zip(raw, candidate_vectors)}
    max_per_minute: dict[int, int] = {}
    script_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    bucket_count = max(1, len(set(int(c.start_time // 60) for c in raw)))
    per_minute_target = max(4, min(7, int(math.ceil(max_candidates / bucket_count))))
    proxy_quota = max(3, max_candidates // 6) if any(c.source_type != "transcript" for c in raw) else 0
    max_per_script = max(4, int(math.ceil(max_candidates * 0.7)))
    for cand in raw:
        bucket = int(cand.start_time // 60)
        if max_per_minute.get(bucket, 0) >= per_minute_target:
            continue
        script = candidate_script_bucket(cand.text, cand.source_type)
        proxy_count = sum(count for source, count in source_counts.items() if source != "transcript")
        if cand.source_type == "transcript" and script_counts.get(script, 0) >= max_per_script:
            continue
        # Preserve a small quota for non-transcript signal-driven discoveries
        # even when they overlap transcript windows; they supply distinct evidence.
        preserve_proxy = cand.source_type != "transcript" and proxy_count < proxy_quota
        # Avoid nearly identical windows during local prefiltering.
        duplicate = False
        cand_vec = vectors_by_id.get(cand.candidate_id, [])
        for kept in selected:
            kept_vec = vectors_by_id.get(kept.candidate_id, [])
            if _is_duplicate_candidate_pair(cand, kept, cand_vec, kept_vec):
                duplicate = True
                break
        if duplicate and not preserve_proxy:
            continue
        selected.append(cand)
        max_per_minute[bucket] = max_per_minute.get(bucket, 0) + 1
        script_counts[script] = script_counts.get(script, 0) + 1
        source_counts[cand.source_type] = source_counts.get(cand.source_type, 0) + 1
        if len(selected) >= max_candidates:
            break

    return selected
