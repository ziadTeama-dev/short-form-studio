"""Per-shot framing planning and transition handling.

A single decision for a whole clip is wrong whenever the clip contains more
than one kind of shot -- which is most real footage. A talking head, a wide
two-shot, and a screen recording in the same clip need three different
framings, and forcing one strategy across all of them guarantees at least two
are badly served.

This module reuses the project's existing FFmpeg-native shot detector
(``modules.shot_detector``) rather than introducing a second, incompatible
scene-detection system. It consumes shot boundaries that have already been
computed for the clip, so per-shot planning adds no extra decoding pass.

**Transition handling** is the subtle part. Across a hard cut, pixel
continuity is meaningless: interpolating the crop from shot A's framing to
shot B's produces a phantom camera pan between two unrelated images, which
looks far worse than an honest cut. So tracker identity, camera velocity and
subject incumbency are all reset at boundaries, and the emitted path carries
a duplicated keyframe either side of the cut so the renderer's linear
interpolation cannot smear across it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .camera import CameraMotionConfig, build_predictive_path
from .candidates import FramingCandidate, generate_candidates
from .decision import FramingAction, FramingDecision, decide_framing
from .optimizer import OptimizationResult, optimize_framing
from .relationships import HysteresisSelector
from .targets import TargetTracker, TrackedTarget

# Minimum gap placed between the last keyframe of one shot and the first of
# the next. Small enough to be imperceptible, large enough that the renderer's
# piecewise-linear expression treats them as a step rather than a ramp.
CUT_EPSILON = 0.04


@dataclass
class ShotPlan:
    """Everything decided for one shot."""
    index: int
    start: float
    end: float
    decision: FramingDecision
    winner: FramingCandidate | None
    camera_path: list[tuple[float, float, float, float]] = field(default_factory=list)
    targets: list[TrackedTarget] = field(default_factory=list)
    optimization: OptimizationResult | None = None
    confidence: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def action(self) -> str:
        return self.decision.action

    @property
    def is_crop(self) -> bool:
        return self.decision.is_crop


@dataclass
class ClipFramingPlan:
    """The whole clip's plan: one entry per shot, plus the merged camera path."""
    shots: list[ShotPlan] = field(default_factory=list)
    camera_path: list[tuple[float, float, float, float]] = field(default_factory=list)
    source_ratio: float = 16 / 9

    @property
    def actions(self) -> list[str]:
        return [s.action for s in self.shots]

    @property
    def uses_padding(self) -> bool:
        """True when *any* shot decided against cropping.

        Used for reporting and compatibility fallbacks. The AUTO renderer
        now builds a separate filter branch for each shot, so this property
        does not force the entire clip into a single output mode.
        """
        return any(
            s.action in {FramingAction.PAD.value, FramingAction.PRESERVE_ORIGINAL.value}
            for s in self.shots
        )

    def dominant_action(self) -> str:
        """Compatibility summary: the action covering the most screen time.

        The per-shot AUTO render path does not use this to choose one mode
        for the complete clip. Duration weighting remains useful for legacy
        fallback behavior, summaries, and telemetry.
        """
        if not self.shots:
            return FramingAction.STATIC_REFRAME.value
        totals: dict[str, float] = {}
        for shot in self.shots:
            totals[shot.action] = totals.get(shot.action, 0.0) + shot.duration
        return max(totals.items(), key=lambda kv: kv[1])[0]

    def summary(self) -> dict:
        return {
            "shot_count": len(self.shots),
            "actions": self.actions,
            "dominant_action": self.dominant_action(),
            "uses_padding": self.uses_padding,
            "repairs": sum(
                1 for s in self.shots
                if s.optimization is not None and s.optimization.repaired
            ),
            "mean_confidence": (
                round(sum(s.confidence for s in self.shots) / len(self.shots), 3)
                if self.shots else 0.0
            ),
        }


def split_into_shots(
    start: float, end: float, boundaries: list[float] | None, *, min_duration: float = 1.0
) -> list[tuple[float, float]]:
    """Clip-relative shot windows from absolute source-timeline boundaries.

    Shots shorter than ``min_duration`` are merged into the previous one:
    below about a second there aren't enough sampled frames to make a
    trustworthy framing decision, and a distinct strategy for a sub-second
    flash would read as a glitch anyway.
    """
    start, end = float(start), float(end)
    if end <= start:
        return [(start, max(start + 0.1, end))]
    interior = sorted(
        b for b in (float(x) for x in (boundaries or []))
        if start < b < end
    )
    edges = [start] + interior + [end]
    shots: list[tuple[float, float]] = []
    for a, b in zip(edges, edges[1:]):
        if shots and (b - a) < min_duration:
            shots[-1] = (shots[-1][0], b)
        else:
            shots.append((a, b))
    return shots or [(start, end)]


def plan_shot(
    index: int,
    start: float,
    end: float,
    frames: list[tuple[float, list[dict]]],
    source_ratio: float,
    *,
    allow_padding: bool = True,
    target_ratio: float = 9.0 / 16.0,
    max_iterations: int = 3,
    motion_config: CameraMotionConfig | None = None,
) -> ShotPlan:
    """Analyse one shot end-to-end: track -> decide -> candidates -> repair -> path.

    ``frames``: ``(relative_timestamp, detections)`` for this shot only.
    Identity starts fresh here by construction, which is the correct
    behaviour at a cut.
    """
    tracker = TargetTracker()
    selector = HysteresisSelector()
    per_sample: list[tuple[float, list[TrackedTarget], TrackedTarget | None]] = []
    motion_energy = 0.0
    visible: list[TrackedTarget] = []

    for timestamp, detections in frames:
        visible = tracker.update(detections)
        for det in detections:
            if det.get("category") == "motion":
                motion_energy = max(motion_energy, float(det.get("action_score", 0.0)))
        selection = selector.select(visible)
        per_sample.append((timestamp, list(visible), selection.primary))

    decision = decide_framing(
        visible, source_ratio, motion_energy=motion_energy,
        allow_padding=allow_padding, target_ratio=target_ratio,
    )

    if not decision.crop_required:
        # Non-crop shots need no camera path at all; emitting one would imply
        # movement that isn't going to happen.
        return ShotPlan(
            index=index, start=start, end=end, decision=decision, winner=None,
            camera_path=[], targets=visible, confidence=decision.confidence,
        )

    candidates = generate_candidates(
        visible, decision, source_ratio, target_ratio=target_ratio,
    )
    optimization = optimize_framing(
        visible, decision, source_ratio, candidates,
        target_ratio=target_ratio, max_iterations=max_iterations,
    )
    winner = optimization.winner

    # Build the per-shot camera path aimed at predicted subject positions.
    samples = [
        (timestamp, (winner.center_x, winner.center_y, winner.scale), primary)
        for timestamp, _targets, primary in per_sample
    ]
    path = build_predictive_path(
        samples, motion_config or CameraMotionConfig(),
        start=(winner.center_x, winner.center_y, winner.scale),
    )
    if not decision.tracking_required and path:
        # A static decision means a fixed frame: collapse the path so no
        # residual drift survives into the render.
        path = [(t, winner.center_x, winner.center_y, winner.scale) for t, *_ in path]

    confidence = decision.confidence * (0.75 + 0.25 * winner.score)
    return ShotPlan(
        index=index, start=start, end=end, decision=decision, winner=winner,
        camera_path=path, targets=visible, optimization=optimization,
        confidence=float(min(1.0, confidence)),
    )


def stitch_camera_path(
    plans: list[ShotPlan], clip_duration: float
) -> list[tuple[float, float, float, float]]:
    """Merge per-shot paths into one clip path with hard cuts preserved.

    A duplicated keyframe is placed just before each cut holding the outgoing
    shot's framing, so the renderer's linear interpolation has nowhere to
    ramp: the framing steps at the cut instead of panning across it.
    """
    merged: list[tuple[float, float, float, float]] = []
    for plan in plans:
        if not plan.camera_path:
            continue
        if merged:
            # Trim anything the previous shot emitted at or past this cut, so
            # the hold keyframe genuinely lands *before* the boundary. Without
            # this the previous shot's own final keyframe (at exactly the cut
            # time) leaves no room, and the hold slides past the cut -- which
            # reintroduces the cross-cut ramp this is meant to prevent.
            cut = plan.start
            merged = [pt for pt in merged if pt[0] < cut - CUT_EPSILON]
            if merged:
                _lt, last_x, last_y, last_s = merged[-1]
                merged.append((cut - CUT_EPSILON, last_x, last_y, last_s))
        for t, x, y, s in plan.camera_path:
            absolute = plan.start + t
            if merged and absolute <= merged[-1][0]:
                absolute = merged[-1][0] + 1e-3
            merged.append((absolute, x, y, s))
    if merged and merged[-1][0] < clip_duration:
        _t, x, y, s = merged[-1]
        merged.append((float(clip_duration), x, y, s))
    return merged
