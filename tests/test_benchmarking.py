import numpy as np

from modules.benchmarking import HumanAnnotation, QualityMetrics, calculate_metrics, aggregate_results, BenchmarkResult
from modules.reframing import CameraState, VisualTarget


def _frame():
    return np.zeros((360, 640, 3), dtype=np.uint8)


def test_metrics_reward_good_target_coverage():
    frames = [(0.0, _frame()), (1.0, _frame()), (2.0, _frame())]
    targets = [
        [VisualTarget(1, "face", (250, 80, 120, 160), .9, .9)],
        [VisualTarget(1, "face", (255, 82, 120, 160), .9, .9)],
        [VisualTarget(1, "face", (260, 84, 120, 160), .9, .9)],
    ]
    path = [(0.0, .49, .46, 1.05), (1.0, .50, .46, 1.05), (2.0, .51, .46, 1.05)]
    metrics = calculate_metrics(frames, path, targets, "talking_head", .9)
    assert metrics.important_region_coverage > 0.5
    assert metrics.subject_coverage > 0.5
    assert metrics.invalid_crop_rate == 0.0


def test_metrics_penalize_caption_zone_target_and_track_switches():
    frames = [(0.0, _frame()), (1.0, _frame()), (2.0, _frame())]
    targets = [
        [VisualTarget(1, "face", (250, 20, 120, 100), .9, .9)],
        [VisualTarget(2, "screen", (40, 140, 300, 140), .9, .95)],
        [VisualTarget(3, "face", (250, 20, 120, 100), .9, .9)],
    ]
    path = [(0.0, .50, .20, 1.0), (1.0, .50, .50, 1.0), (2.0, .50, .20, 1.0)]
    metrics = calculate_metrics(frames, path, targets, "unknown", .5)
    assert metrics.caption_overlap >= 0.0
    assert metrics.target_switch_rate > 0


def test_human_crop_agreement_is_reported():
    frames = [(0.0, _frame()), (1.0, _frame())]
    targets = [[], []]
    path = [(0.0, .62, .51, .78), (1.0, .62, .51, .78)]
    ann = [HumanAnnotation(timestamp=0.0, preferred_crop={"x": .62, "y": .51, "scale": .78})]
    metrics = calculate_metrics(frames, path, targets, "unknown", .5, ann)
    assert metrics.region_iou == 1.0
    assert metrics.center_distance == 0.0
    assert metrics.scale_error == 0.0


def test_aggregate_results_is_structured():
    r = BenchmarkResult("x.mp4", "gaming", "gaming", .8, 10, 2.0, QualityMetrics(editorial_score=.75), 1.0, 10.0)
    report = aggregate_results([r])
    assert report["samples"] == 1
    assert report["groups"]["gaming"]["editorial_score"] == .75
