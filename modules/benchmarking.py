"""Benchmarking and quality metrics for the content-aware reframing engine.

The benchmark layer is intentionally independent from rendering/UI. It can score
an externally supplied video directory, optional human annotations, and the
same AUTO reframing pipeline used by the application.
"""
from __future__ import annotations

import json
import math
import os
import resource
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from config import (
    REFRAME_CAPTION_BOTTOM,
    REFRAME_CAPTION_TOP,
    REFRAME_MIN_SCALE,
    REFRAME_MAX_SCALE,
)
from .reframing import CameraState, VisualTarget, estimate_camera_path, perceive, classify_content, policy_for_mode
from .ffmpeg_utils import find_ffmpeg, probe_media, run_command

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class HumanAnnotation:
    start: float | None = None
    end: float | None = None
    timestamp: float | None = None
    focus: str | None = None
    preferred_crop: dict[str, float] | None = None
    label: str | None = None


@dataclass
class QualityMetrics:
    important_region_coverage: float = 0.0
    subject_coverage: float = 0.0
    crop_stability: float = 0.0
    mean_camera_velocity: float = 0.0
    peak_camera_velocity: float = 0.0
    camera_acceleration: float = 0.0
    direction_reversals: int = 0
    zoom_change: float = 0.0
    caption_overlap: float = 0.0
    target_switch_rate: float = 0.0
    invalid_crop_rate: float = 0.0
    focus_agreement: float | None = None
    region_iou: float | None = None
    center_distance: float | None = None
    scale_error: float | None = None
    composition_error: float | None = None
    editorial_score: float = 0.0


@dataclass
class BenchmarkResult:
    video: str
    content_type: str
    expected_content_type: str | None
    confidence: float
    frames: int
    duration_s: float
    metrics: QualityMetrics
    runtime_s: float
    processing_fps: float
    detector: str = "lightweight"
    errors: list[str] = field(default_factory=list)
    debug_report: str | None = None
    cpu_time_s: float = 0.0
    peak_memory_mb: float = 0.0


def _clamp01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _metric_profile(mode: str) -> dict[str, float]:
    # Movement is penalized less for action-heavy material and more for text/screen material.
    profiles = {
        "sports": {"movement": .65, "accel": .08, "reversal": .25},
        "gaming": {"movement": .72, "accel": .10, "reversal": .30},
        "action": {"movement": .70, "accel": .10, "reversal": .30},
        "reaction": {"movement": .85, "accel": .15, "reversal": .40},
        "talking_head": {"movement": 1.00, "accel": .24, "reversal": .85},
        "two_person": {"movement": .95, "accel": .20, "reversal": .70},
        "group": {"movement": .90, "accel": .18, "reversal": .60},
        "screen": {"movement": 1.10, "accel": .25, "reversal": .90},
        "tutorial": {"movement": 1.05, "accel": .22, "reversal": .80},
        "presentation": {"movement": 1.05, "accel": .22, "reversal": .80},
    }
    return profiles.get(mode, {"movement": .95, "accel": .20, "reversal": .70})


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(1e-9, aw * ah + bw * bh - inter)
    return float(inter / union)


def _crop_rect_normalized(state: CameraState, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
    # Crop aspect is 9:16 and scale=1 means the widest valid crop.
    crop_h = min(1.0, 1.0 / max(1e-6, state.scale))
    crop_w = crop_h * (9.0 / 16.0) * (frame_h / max(1.0, frame_w))
    crop_w = min(1.0, crop_w)
    x = float(np.clip(state.center_x - crop_w / 2.0, 0.0, 1.0 - crop_w))
    y = float(np.clip(state.center_y - crop_h / 2.0, 0.0, 1.0 - crop_h))
    return x, y, crop_w, crop_h


def _target_rect_norm(target: VisualTarget, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
    x, y, w, h = target.bbox
    return x / frame_w, y / frame_h, w / frame_w, h / frame_h


def _coverage(crop: tuple[float, float, float, float], target: tuple[float, float, float, float]) -> float:
    return _bbox_iou(crop, target) / max(1e-9, target[2] * target[3]) * (target[2] * target[3]) if _bbox_iou(crop, target) >= 0 else 0.0


def _intersection_fraction(crop: tuple[float, float, float, float], target: tuple[float, float, float, float]) -> float:
    cx, cy, cw, ch = crop
    tx, ty, tw, th = target
    ix1, iy1 = max(cx, tx), max(cy, ty)
    ix2, iy2 = min(cx + cw, tx + tw), min(cy + ch, ty + th)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    return (iw * ih) / max(1e-9, tw * th)


def _importance_targets(targets: Iterable[VisualTarget], policy, frame_w: int, frame_h: int) -> list[tuple[VisualTarget, float]]:
    from .reframing import importance_score
    scored = [(t, importance_score(t, policy, frame_w, frame_h)) for t in targets]
    return sorted(scored, key=lambda item: item[1], reverse=True)


def calculate_metrics(
    frames: list[tuple[float, np.ndarray]],
    camera_path: list[tuple[float, float, float, float]],
    targets_by_frame: list[list[VisualTarget]],
    mode: str,
    confidence: float,
    annotations: list[HumanAnnotation] | None = None,
) -> QualityMetrics:
    if not frames or not camera_path:
        return QualityMetrics(invalid_crop_rate=1.0)

    policy = policy_for_mode(mode, confidence)
    coverage_values: list[float] = []
    subject_values: list[float] = []
    caption_hits = 0
    invalid = 0
    camera_points = [(p[1], p[2], p[3]) for p in camera_path]
    velocities: list[float] = []
    accel: list[float] = []
    direction_changes = 0
    zoom_delta = 0.0
    switches = 0
    prev_target_signature: str | None = None

    for idx, ((_, frame), point, targets) in enumerate(zip(frames, camera_path, targets_by_frame)):
        h, w = frame.shape[:2]
        state = CameraState(point[1], point[2], point[3])
        x, y, cw, ch = _crop_rect_normalized(state, w, h)
        if x < -1e-6 or y < -1e-6 or x + cw > 1.000001 or y + ch > 1.000001 or state.scale < REFRAME_MIN_SCALE - 1e-6 or state.scale > REFRAME_MAX_SCALE + 1e-6:
            invalid += 1

        scored = _importance_targets(targets, policy, w, h)
        important = scored[:3]
        if important:
            weighted = []
            denom = 0.0
            for target, score in important:
                frac = _intersection_fraction((x, y, cw, ch), _target_rect_norm(target, w, h))
                weighted.append(frac * score)
                denom += max(1e-6, score)
            coverage_values.append(sum(weighted) / denom)
            primary_frac = _intersection_fraction((x, y, cw, ch), _target_rect_norm(important[0][0], w, h))
            subject_values.append(primary_frac)
            primary_target = important[0][0]
            # Detector IDs can be frame-local. Use semantic class + coarse location
            # so a moving face is not counted as a new target every frame.
            qx = int(np.clip((primary_target.center[0] / w) * 4.0, 0, 3))
            signature = f"{primary_target.category}:{qx}"
            if prev_target_signature and signature != prev_target_signature:
                switches += 1
            prev_target_signature = signature
        else:
            coverage_values.append(0.0)
            subject_values.append(0.0)

        # Conservative caption safety estimate in crop coordinates: penalize a
        # target only when the reframed composition puts it in a caption zone.
        for target, _score in important[:2]:
            tx, ty, tw, th = _target_rect_norm(target, w, h)
            target_cx = tx + tw / 2.0
            target_cy = ty + th / 2.0
            rel_y = (target_cy - y) / max(1e-6, ch)
            if 0.0 <= target_cx <= 1.0 and REFRAME_CAPTION_TOP <= rel_y <= REFRAME_CAPTION_BOTTOM:
                caption_hits += 1
                break

        if idx > 0:
            px, py, ps = camera_points[idx - 1]
            dt = max(1e-6, frames[idx][0] - frames[idx - 1][0])
            vx = (state.center_x - px) / dt
            vy = (state.center_y - py) / dt
            v = math.hypot(vx, vy)
            velocities.append(v)
            zoom_delta += abs(state.scale - ps)
            if idx > 1:
                ppx, ppy, _ = camera_points[idx - 2]
                dt_prev = max(1e-6, frames[idx - 1][0] - frames[idx - 2][0])
                pvx = (px - ppx) / dt_prev
                pvy = (py - ppy) / dt_prev
                accel.append(abs(v - math.hypot(pvx, pvy)) / dt)
                if np.sign(vx) != np.sign(pvx) and abs(vx) > 0.01 and abs(pvx) > 0.01:
                    direction_changes += 1

    denom_time = max(1e-6, frames[-1][0] - frames[0][0])
    mean_v = float(np.mean(velocities)) if velocities else 0.0
    peak_v = float(np.max(velocities)) if velocities else 0.0
    mean_acc = float(np.mean(accel)) if accel else 0.0
    profile = _metric_profile(mode)
    # Lower movement variance is more stable; action modes intentionally tolerate
    # higher camera velocity and acceleration than screen/podcast content.
    reversal_rate = direction_changes / max(1, len(camera_path))
    stability = _clamp01(1.0 - min(1.0, mean_v * 1.8 * profile["movement"] + mean_acc * profile["accel"] + reversal_rate * profile["reversal"]))
    target_switch_rate = switches / max(1e-6, denom_time / 60.0)
    switch_quality = _clamp01(1.0 - min(1.0, target_switch_rate / 12.0))
    caption_overlap = caption_hits / max(1, len(camera_path))
    editorial = _clamp01(
        0.25 * float(np.mean(coverage_values))
        + 0.18 * float(np.mean(subject_values))
        + 0.18 * stability
        + 0.12 * switch_quality
        + 0.10 * (1.0 - caption_overlap)
        + 0.09 * _clamp01(1.0 - mean_v * 1.3)
        + 0.08 * _clamp01(1.0 - zoom_delta / max(1.0, len(camera_path) * 0.04))
        - 0.12 * (invalid / max(1, len(camera_path)))
    )

    metrics = QualityMetrics(
        important_region_coverage=_clamp01(float(np.mean(coverage_values))),
        subject_coverage=_clamp01(float(np.mean(subject_values))),
        crop_stability=stability,
        mean_camera_velocity=mean_v,
        peak_camera_velocity=peak_v,
        camera_acceleration=mean_acc,
        direction_reversals=direction_changes,
        zoom_change=float(zoom_delta),
        caption_overlap=_clamp01(caption_overlap),
        target_switch_rate=float(target_switch_rate),
        invalid_crop_rate=invalid / max(1, len(camera_path)),
        editorial_score=editorial,
    )

    if annotations:
        focus_scores, ious, centers, scales, comp_errors = [], [], [], [], []
        for ann in annotations:
            if ann.preferred_crop:
                t = ann.timestamp if ann.timestamp is not None else (ann.start if ann.start is not None else 0.0)
                closest = min(camera_path, key=lambda p: abs(p[0] - t))
                ai = CameraState(closest[1], closest[2], closest[3])
                human = CameraState(float(ann.preferred_crop.get("x", .5)), float(ann.preferred_crop.get("y", .5)), float(ann.preferred_crop.get("scale", 1.0)))
                ai_crop = _crop_rect_normalized(ai, frames[0][1].shape[1], frames[0][1].shape[0])
                human_crop = _crop_rect_normalized(human, frames[0][1].shape[1], frames[0][1].shape[0])
                ious.append(_bbox_iou(ai_crop, human_crop))
                centers.append(math.hypot(ai.center_x - human.center_x, ai.center_y - human.center_y))
                scales.append(abs(ai.scale - human.scale))
                comp_errors.append((1.0 - ious[-1]) + centers[-1] + scales[-1])
            if ann.focus:
                anchor = ann.timestamp if ann.timestamp is not None else (ann.start or 0.0)
                closest_idx = min(range(len(frames)), key=lambda i: abs(frames[i][0] - anchor))
                top = _importance_targets(targets_by_frame[closest_idx], policy, frames[closest_idx][1].shape[1], frames[closest_idx][1].shape[0])
                predicted = top[0][0].category if top else None
                focus_scores.append(1.0 if predicted == ann.focus else 0.0)
        if focus_scores:
            metrics.focus_agreement = float(np.mean(focus_scores))
        if ious:
            metrics.region_iou = float(np.mean(ious))
            metrics.center_distance = float(np.mean(centers))
            metrics.scale_error = float(np.mean(scales))
            metrics.composition_error = float(np.mean(comp_errors))

    return metrics


def load_annotations(path: str | Path | None) -> list[HumanAnnotation]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("annotations", [])
    out: list[HumanAnnotation] = []
    for row in rows:
        if isinstance(row, dict):
            out.append(HumanAnnotation(
                start=float(row["start"]) if row.get("start") is not None else None,
                end=float(row["end"]) if row.get("end") is not None else None,
                timestamp=float(row["timestamp"]) if row.get("timestamp") is not None else None,
                focus=str(row["focus"]) if row.get("focus") is not None else None,
                preferred_crop=row.get("preferred_crop"),
                label=str(row["label"]) if row.get("label") is not None else None,
            ))
    return out


def _extract_benchmark_frames(path: Path, count: int = 36) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else 0.0
    indices = np.linspace(0, max(0, total - 1), max(8, min(count, total or count))).astype(int)
    frames: list[tuple[float, np.ndarray]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append((float(idx / fps), frame))
    cap.release()
    return frames


def _targets_for_frames(frames: list[tuple[float, np.ndarray]], strong_detector: Any | None = None) -> list[list[VisualTarget]]:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    out: list[list[VisualTarget]] = []
    prev = None
    for _t, frame in frames:
        current = perceive(frame, prev, cascade)
        if strong_detector is not None:
            try:
                detections = strong_detector.detect(frame)
                next_id = 4000
                for det in detections:
                    current.append(VisualTarget(
                        target_id=next_id, category=str(det.category), bbox=det.bbox,
                        confidence=float(det.confidence), importance=float(det.confidence), source=det.source,
                    ))
                    next_id += 1
            except Exception:
                # A/B benchmarking should never make the dataset unusable when
                # an optional model fails on one sample.
                pass
        out.append(current)
        prev = frame
    return out


def benchmark_video(path: Path, *, annotation_path: Path | None = None, detector: str = "lightweight", debug_dir: Path | None = None, strong_detector: Any | None = None) -> BenchmarkResult:
    started = time.perf_counter()
    cpu_started = time.process_time()
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    errors: list[str] = []
    meta = probe_media(path)
    frames = _extract_benchmark_frames(path)
    if not frames:
        return BenchmarkResult(path.name, "unknown", None, 0.0, 0, float(meta.get("duration", 0.0)), QualityMetrics(invalid_crop_rate=1.0), 0.0, 0.0, detector=detector, errors=["no_frames"])
    targets = _targets_for_frames(frames, strong_detector=strong_detector)
    face_counts = [sum(t.category == "face" for t in ts) for ts in targets]
    screen_scores = [max([t.importance for t in ts if t.category == "screen"], default=0.0) for ts in targets]
    motion_scores = [max([t.action_score for t in ts if t.category == "motion"], default=0.0) for ts in targets]
    mode, conf = classify_content("auto", face_counts, screen_scores, motion_scores)
    camera_path, _fallback, mode2, conf2 = estimate_camera_path(frames, None, detector=strong_detector)
    mode = mode2 or mode
    conf = conf2 or conf
    annotations = load_annotations(annotation_path)
    metrics = calculate_metrics(frames, camera_path, targets, mode, conf, annotations)

    debug_file = None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug_path = debug_dir / f"{path.stem}.json"
        from .reframing import detect_focus_events
        events = detect_focus_events(frames, targets, camera_path, policy_for_mode(mode, conf))
        debug_payload = {
            "video": path.name,
            "mode": mode,
            "confidence": conf,
            "points": [
                {"t": t, "x": x, "y": y, "scale": scale}
                for t, x, y, scale in camera_path
            ],
            "target_counts": [len(ts) for ts in targets],
            "focus_events": [
                {"t": e.timestamp, "event": e.event, "previous": e.previous_category, "current": e.current_category, "confidence": e.confidence, "reason": e.reason}
                for e in events
            ],
        }
        debug_path.write_text(json.dumps(debug_payload, indent=2), encoding="utf-8")
        # Generate sparse debug overlays to make tuning failures inspectable.
        overlay_dir = debug_dir / f"{path.stem}_overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for idx in np.linspace(0, len(frames) - 1, min(6, len(frames))).astype(int):
            t, frame = frames[idx]
            canvas = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)
            for target, score in _importance_targets(targets[idx], policy_for_mode(mode, conf), frame.shape[1], frame.shape[0])[:8]:
                x, y, bw, bh = target.bbox
                cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 220, 255), 2)
                cv2.putText(canvas, f"{target.category}:{score:.2f}", (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 220, 255), 1, cv2.LINE_AA)
            point = camera_path[min(idx, len(camera_path)-1)]
            crop = _crop_rect_normalized(CameraState(point[1], point[2], point[3]), frame.shape[1], frame.shape[0])
            rx, ry, rw, rh = crop
            cv2.rectangle(canvas, (int(rx*frame.shape[1]), int(ry*frame.shape[0])), (int((rx+rw)*frame.shape[1]), int((ry+rh)*frame.shape[0])), (80, 255, 80), 3)
            cv2.putText(canvas, f"MODE {mode}  X={point[1]:.2f} Y={point[2]:.2f} S={point[3]:.2f}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 255, 80), 2, cv2.LINE_AA)
            cv2.imwrite(str(overlay_dir / f"{idx:03d}.jpg"), canvas)
        debug_file = str(debug_path)

    elapsed = max(1e-6, time.perf_counter() - started)
    return BenchmarkResult(
        video=path.name,
        content_type=mode,
        expected_content_type=dataset_mode_from_path(path),
        confidence=conf,
        frames=len(frames),
        duration_s=float(meta.get("duration", frames[-1][0] if frames else 0.0)),
        metrics=metrics,
        runtime_s=elapsed,
        processing_fps=len(frames) / elapsed,
        detector=detector,
        errors=errors,
        debug_report=debug_file,
        cpu_time_s=max(0.0, time.process_time() - cpu_started),
        peak_memory_mb=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 if os.name == "posix" else 1.0),
    )


def discover_videos(dataset: Path) -> list[Path]:
    if dataset.is_file() and dataset.suffix.lower() in VIDEO_EXTENSIONS:
        return [dataset]
    return sorted(p for p in dataset.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def dataset_mode_from_path(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    known = {m for m in ("podcast", "interview", "two_person", "reaction", "gaming", "sports", "screen_recording", "tutorial", "presentation", "action", "storytelling", "documentary", "unknown")}
    for part in reversed(parts):
        if part in known:
            return part
    return "unknown"


def aggregate_results(results: list[BenchmarkResult]) -> dict[str, Any]:
    if not results:
        return {"samples": 0, "groups": {}}
    group: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        group.setdefault(result.content_type, []).append(result)
    groups: dict[str, Any] = {}
    for mode, rows in sorted(group.items()):
        def avg(field: str) -> float:
            return float(np.mean([getattr(r.metrics, field) for r in rows]))
        groups[mode] = {
            "samples": len(rows),
            "editorial_score": avg("editorial_score"),
            "important_region_coverage": avg("important_region_coverage"),
            "subject_coverage": avg("subject_coverage"),
            "crop_stability": avg("crop_stability"),
            "caption_overlap": avg("caption_overlap"),
            "target_switch_rate": avg("target_switch_rate"),
            "invalid_crop_rate": avg("invalid_crop_rate"),
            "processing_fps": float(np.mean([r.processing_fps for r in rows])),
            "cpu_time_s": float(np.mean([r.cpu_time_s for r in rows])),
            "peak_memory_mb": float(np.max([r.peak_memory_mb for r in rows])),
        }
    return {"samples": len(results), "groups": groups}


def write_report(results: list[BenchmarkResult], output: Path) -> None:
    payload = {
        "results": [
            {
                **asdict(r),
                "metrics": asdict(r.metrics),
            }
            for r in results
        ],
        "aggregate": aggregate_results(results),
        "generated_at": time.time(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
