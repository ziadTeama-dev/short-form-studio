"""Shared content-type vocabulary and adaptive scoring weights."""
from __future__ import annotations

from typing import Final

CONTENT_TYPES: Final[tuple[str, ...]] = (
    "podcast", "interview", "business", "entrepreneurship", "education",
    "news", "sports", "gaming", "comedy", "reaction", "storytelling",
    "documentary", "motivation", "tutorial", "technology", "finance",
    "movies_commentary", "speech", "debate", "street_interview",
    "lifestyle", "drama", "lecture", "multi_speaker", "animation", "other",
)

BASE_WEIGHTS = {
    "hook": 0.12, "retention": 0.14, "emotion": 0.10, "value": 0.10,
    "visual": 0.08, "context": 0.10, "shareability": 0.08, "curiosity": 0.08,
    "novelty": 0.05, "entertainment": 0.05, "comment": 0.04, "rewatch": 0.04,
    "narrative": 0.04, "payoff": 0.04, "audio": 0.04,
    # Used by existing education/debate bias rules; without base weights these
    # dimensions silently disappeared during normalization.
    "clarity": 0.04, "conflict": 0.04,
}

_CONTENT_BIASES = {
    "comedy": {"entertainment": .08, "rewatch": .06, "emotion": .04, "payoff": .04, "value": -.06},
    "education": {"value": .09, "curiosity": .06, "clarity": .04, "payoff": .03, "entertainment": -.04},
    "tutorial": {"value": .10, "curiosity": .06, "payoff": .03, "visual": .02},
    "storytelling": {"narrative": .10, "emotion": .07, "payoff": .06, "curiosity": .04},
    "podcast": {"retention": .05, "shareability": .04, "context": .03},
    "interview": {"emotion": .05, "curiosity": .05, "comment": .03},
    "debate": {"comment": .09, "curiosity": .06, "conflict": .04},
    "gaming": {"visual": .10, "rewatch": .06, "entertainment": .06, "audio": .03},
    "sports": {"visual": .10, "emotion": .07, "rewatch": .06, "audio": .03},
    "reaction": {"emotion": .08, "visual": .07, "entertainment": .06},
    "news": {"context": .07, "value": .06, "curiosity": .05},
    "motivation": {"emotion": .09, "shareability": .06, "payoff": .04},
    "animation": {"entertainment": .08, "visual": .08, "rewatch": .05, "value": -.04},
}


def normalized_weights(content_type: str) -> dict[str, float]:
    weights = dict(BASE_WEIGHTS)
    for key, delta in _CONTENT_BIASES.get(content_type, {}).items():
        if key in weights:
            weights[key] += delta
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def weighted_virality(scores: dict[str, int], content_type: str = "other") -> int:
    weights = normalized_weights(content_type)
    value = sum(scores.get(k, 50) * w for k, w in weights.items())
    # Hard safety against an apparently viral but contextless clip.
    if scores.get("story_completeness", 100) < 80:
        value *= 0.70
    if scores.get("context", 100) < 45:
        value *= 0.82
    return max(1, min(100, round(value)))
