"""Reframing benchmark CLI.

Examples:
  python benchmark.py --dataset benchmarks/
  python benchmark.py --dataset benchmarks/ --report reports/reframing.json
  python benchmark.py --dataset benchmarks/ --detector strong --model yolo11n.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.benchmarking import (
    BenchmarkResult,
    aggregate_results,
    benchmark_video,
    dataset_mode_from_path,
    discover_videos,
    write_report,
)
from modules.strong_detector import StrongDetectorUnavailable, UltralyticsDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark AUTO reframing quality on external videos.")
    parser.add_argument("--dataset", required=True, help="Video file or directory of benchmark videos")
    parser.add_argument("--report", default="reports/reframing_benchmark.json")
    parser.add_argument("--debug-dir", default="reports/reframing_debug")
    parser.add_argument("--detector", choices=("lightweight", "strong"), default="lightweight")
    parser.add_argument("--ab", action="store_true", help="Run lightweight and strong detector side-by-side when the strong detector is available")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = Path(args.dataset)
    videos = discover_videos(dataset)
    if not videos:
        print(f"No videos found under {dataset}")
        return 2

    detector_name = "lightweight"
    strong_detector = None
    if args.detector == "strong" or args.ab:
        try:
            strong_detector = UltralyticsDetector(args.model, confidence=args.confidence)
            detector_name = f"ultralytics:{args.model}"
        except StrongDetectorUnavailable as exc:
            print(f"Strong detector unavailable: {exc}")
            if args.detector == "strong":
                print("Falling back to lightweight detector so the benchmark remains runnable.")

    results: list[BenchmarkResult] = []
    for video in videos:
        ann = video.with_suffix(".json")
        if not ann.exists() and dataset.is_dir():
            candidate = dataset / "annotations" / video.relative_to(dataset).with_suffix(".json")
            ann = candidate if candidate.exists() else ann
        ann_path = ann if ann.exists() else None

        if args.ab and strong_detector is not None:
            base = benchmark_video(video, annotation_path=ann_path, detector="lightweight", debug_dir=Path(args.debug_dir) / "lightweight")
            strong = benchmark_video(video, annotation_path=ann_path, detector=detector_name, debug_dir=Path(args.debug_dir) / "strong", strong_detector=strong_detector)
            results.extend([base, strong])
            print(json.dumps({
                "video": video.name,
                "comparison": {
                    "lightweight_editorial": round(base.metrics.editorial_score, 3),
                    "strong_editorial": round(strong.metrics.editorial_score, 3),
                    "editorial_delta": round(strong.metrics.editorial_score - base.metrics.editorial_score, 3),
                    "lightweight_fps": round(base.processing_fps, 2),
                    "strong_fps": round(strong.processing_fps, 2),
                }
            }))
        else:
            result = benchmark_video(video, annotation_path=ann_path, detector=detector_name, debug_dir=Path(args.debug_dir), strong_detector=strong_detector if args.detector == "strong" else None)
            result.content_type = result.content_type or dataset_mode_from_path(video)
            results.append(result)
            print(json.dumps({
                "video": result.video,
                "mode": result.content_type,
                "expected_category": result.expected_content_type,
                "editorial_score": round(result.metrics.editorial_score, 3),
                "important_region_coverage": round(result.metrics.important_region_coverage, 3),
                "crop_stability": round(result.metrics.crop_stability, 3),
                "processing_fps": round(result.processing_fps, 2),
            }))

    output = Path(args.report)
    write_report(results, output)
    print(json.dumps(aggregate_results(results), indent=2))
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
