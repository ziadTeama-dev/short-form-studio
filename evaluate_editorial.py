"""Evaluate short-form candidate quality from private human-annotated JSONL files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.editorial_benchmark import evaluate_editorial_benchmark, read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="JSONL of human source/highlight annotations")
    parser.add_argument("--predictions", required=True, help="JSONL of candidate intervals and optional human review labels")
    parser.add_argument("--out", default="reports/editorial_benchmark.json", help="Output JSON report path")
    parser.add_argument("--top-k", type=int, default=5, help="Number of ranked candidates evaluated per source")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Interval IoU threshold for highlight matches")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_editorial_benchmark(
        read_jsonl(args.annotations),
        read_jsonl(args.predictions),
        top_k=args.top_k,
        iou_threshold=args.iou_threshold,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "report_path": str(output),
        "annotation_source_count": report["annotation_source_count"],
        "prediction_source_count": report["prediction_source_count"],
        "sources_with_both_annotation_and_prediction": report["sources_with_both_annotation_and_prediction"],
        "overall": report["overall"],
    }, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
