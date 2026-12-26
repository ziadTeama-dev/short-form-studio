"""CaptionAnimator — the word "pop" animation as an ASS transform.

Sequence (section 3): starts slightly smaller, quickly scales up with a
slight overshoot, then settles to its resting size:

    pop_start_scale  --(fast)-->  active_word_scale * pop_overshoot  --(settle)-->  active_word_scale

Implemented as ASS `\\t(t1, t2, ...)` animated-transform tags anchored to the
*start of the Dialogue event itself*. Because the renderer emits one
sub-event per newly-active word (see renderer.py), t=0 always lines up
exactly with the moment that word starts being spoken — no separate timer
bookkeeping needed.
"""
from __future__ import annotations

from .config import CaptionConfig


def pop_transform_tag(config: CaptionConfig) -> str:
    """Return the ASS override fragment (no surrounding braces) implementing
    the pop-in animation for the currently active word, or a plain static
    scale tag if `pop_animation` is disabled.
    """
    target = config.active_word_scale * 100.0
    if not config.pop_animation:
        return f"\\fscx{target:.0f}\\fscy{target:.0f}"

    start = config.pop_start_scale * 100.0
    peak = config.active_word_scale * config.pop_overshoot * 100.0
    duration = max(60, int(config.pop_duration_ms))
    t_peak = int(duration * 0.55)

    return (
        f"\\fscx{start:.0f}\\fscy{start:.0f}"
        f"\\t(0,{t_peak},\\fscx{peak:.0f}\\fscy{peak:.0f})"
        f"\\t({t_peak},{duration},\\fscx{target:.0f}\\fscy{target:.0f})"
    )


def static_scale_tag(scale: float) -> str:
    """A plain (non-animated) scale override, used for persistently
    emphasized-but-not-currently-active words."""
    pct = scale * 100.0
    return f"\\fscx{pct:.0f}\\fscy{pct:.0f}"
