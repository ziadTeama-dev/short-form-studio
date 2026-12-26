"""Predictive camera path generation.

The existing ``optimize_crop`` moves the camera toward where the subject *is*,
rate-limited by ``REFRAME_MAX_CROP_SPEED``. That is structurally reactive: by
the time the camera arrives, the subject has moved on, so a steadily moving
subject sits permanently behind centre and drifts toward the trailing edge.

This module aims at where the subject *will be*, and adds the dampers that
keep that from becoming twitchy:

* **Prediction horizon** -- aim at the extrapolated position, scaled by how
  much the track is trusted (a shaky identity should not be led aggressively).
* **Dead zone** -- inside a small radius, do not move at all. This is what
  stops the sub-perceptual jitter the validator flags as "nervous camera";
  real editors hold a frame rather than micro-correct it.
* **Acceleration limit** -- the camera's *velocity* changes gradually, so
  moves ease in and out instead of snapping to full speed.
* **Deceleration on approach** -- slow down near the target so the move
  settles instead of overshooting and oscillating.

All pure functions over normalized coordinates: no video, no ffmpeg.
"""
from __future__ import annotations

from dataclasses import dataclass

from .targets import TrackedTarget, TrackState


@dataclass
class CameraMotionConfig:
    """Tunables for the predictive camera. Defaults are deliberately gentle."""
    prediction_horizon: float = 1.6     # in sampled-frame steps
    dead_zone: float = 0.012            # normalized radius of "close enough"
    max_speed: float = 0.070            # per sampled step
    max_acceleration: float = 0.022     # change in speed per step
    deceleration_distance: float = 0.06  # start easing within this distance
    settle_factor: float = 0.55         # fraction of remaining error per step
    max_zoom_speed: float = 0.020


def predict_position(
    target: TrackedTarget, horizon: float, *, confidence_scaling: bool = True
) -> tuple[float, float]:
    """Extrapolate a target's centre ``horizon`` sampled-steps ahead.

    Leading a target the engine isn't sure about is worse than not leading at
    all -- a wrong prediction moves the camera away from a subject who never
    went there. So the horizon is scaled down by track trust, and an
    UNCERTAIN/LOST track isn't led at all.
    """
    cx, cy = target.center
    if confidence_scaling:
        if target.state in {TrackState.UNCERTAIN.value, TrackState.LOST.value}:
            return cx, cy
        trust = max(0.0, min(1.0, 0.5 * target.persistence + 0.5 * target.confidence))
        horizon = horizon * trust
    return cx + target.velocity[0] * horizon, cy + target.velocity[1] * horizon


def step_camera(
    current: tuple[float, float, float],
    desired: tuple[float, float, float],
    velocity: tuple[float, float],
    config: CameraMotionConfig,
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """Advance the camera one step toward ``desired``.

    Returns ``(new_state, new_velocity)`` where state is ``(x, y, scale)``.
    """
    cx, cy, cs = current
    dx, dy, ds = desired[0] - cx, desired[1] - cy, desired[2] - cs
    distance = (dx * dx + dy * dy) ** 0.5

    # --- Dead zone: hold the frame rather than micro-correcting. -----------
    if distance < config.dead_zone:
        # Bleed off velocity so the camera comes to rest instead of gliding.
        new_v = (velocity[0] * 0.5, velocity[1] * 0.5)
        scale_step = max(-config.max_zoom_speed, min(config.max_zoom_speed, ds * 0.5))
        return (cx + new_v[0], cy + new_v[1], cs + scale_step), new_v

    # --- Target speed, eased down on approach so the move settles. ---------
    target_speed = config.max_speed
    if distance < config.deceleration_distance:
        target_speed *= max(0.18, distance / max(1e-6, config.deceleration_distance))
    desired_vx = dx / max(1e-6, distance) * min(target_speed, distance * config.settle_factor)
    desired_vy = dy / max(1e-6, distance) * min(target_speed, distance * config.settle_factor)

    # --- Acceleration limit: velocity changes gradually. -------------------
    avx = desired_vx - velocity[0]
    avy = desired_vy - velocity[1]
    accel = (avx * avx + avy * avy) ** 0.5
    if accel > config.max_acceleration:
        k = config.max_acceleration / accel
        avx, avy = avx * k, avy * k
    new_vx, new_vy = velocity[0] + avx, velocity[1] + avy

    speed = (new_vx * new_vx + new_vy * new_vy) ** 0.5
    if speed > config.max_speed:
        k = config.max_speed / speed
        new_vx, new_vy = new_vx * k, new_vy * k

    scale_step = max(-config.max_zoom_speed, min(config.max_zoom_speed, ds * 0.5))
    return (cx + new_vx, cy + new_vy, cs + scale_step), (new_vx, new_vy)


def build_predictive_path(
    samples: list[tuple[float, tuple[float, float, float], TrackedTarget | None]],
    config: CameraMotionConfig | None = None,
    *,
    start: tuple[float, float, float] | None = None,
) -> list[tuple[float, float, float, float]]:
    """Turn per-sample desired states into a smooth, predictive camera path.

    ``samples``: ``(timestamp, desired_state, primary_target_or_None)``.
    Returns ``[(t, x, y, scale), ...]``.
    """
    config = config or CameraMotionConfig()
    if not samples:
        return []

    state = start or samples[0][1]
    velocity = (0.0, 0.0)
    path: list[tuple[float, float, float, float]] = []

    for timestamp, desired, primary in samples:
        aim = desired
        if primary is not None:
            # Aim ahead of the subject, keeping the requested zoom.
            px, py = predict_position(primary, config.prediction_horizon)
            aim = (px, py, desired[2])
        state, velocity = step_camera(state, aim, velocity, config)
        state = (
            float(min(max(state[0], 0.0), 1.0)),
            float(min(max(state[1], 0.08), 0.92)),
            float(max(1.0, state[2])),
        )
        path.append((float(timestamp), state[0], state[1], state[2]))
    return path


def edge_violations(
    path: list[tuple[float, float, float, float]],
    target_positions: list[tuple[float, float]],
    *,
    source_ratio: float,
    target_ratio: float = 9.0 / 16.0,
    safe_margin: float = 0.12,
) -> int:
    """Count samples where the subject sits outside the crop's safe region.

    This is the metric that shows whether prediction actually helped: a
    reactive camera trails a moving subject toward the edge of frame, and each
    such sample is a near-miss that a viewer reads as bad tracking.
    """
    crop_w = min(1.0, target_ratio / max(1e-6, source_ratio))
    violations = 0
    for (_t, cx, cy, scale), (tx, _ty) in zip(path, target_positions):
        width = crop_w / max(1e-6, scale)
        left, right = cx - width / 2.0, cx + width / 2.0
        margin = width * safe_margin
        if tx < left + margin or tx > right - margin:
            violations += 1
    return violations
