"""Cross-job analytics ledger.

Every clip a job renders carries a rich set of predicted signals (hook,
retention, novelty, content type, chosen reframing strategy, chosen caption
preset...) that today only exist inside one Streamlit session and vanish
when the tab closes. This module appends one JSON-line record per rendered
clip to a durable local ledger (``output/analytics_log.jsonl`` by default)
so a creator running this tool daily can eventually look back and ask "what
kind of hook/content-type combination is actually scoring highest for me?"

Append-only JSONL was chosen over CSV/SQLite deliberately: it survives a
crash mid-write better than a CSV with a torn last line, needs no schema
migration when a new field is added (older records simply lack the new
key), and is trivial to `tail` or stream-parse.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterable

_WRITE_LOCK = threading.Lock()

DEFAULT_LEDGER_NAME = "analytics_log.jsonl"


def default_ledger_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / DEFAULT_LEDGER_NAME


def append_clip_record(ledger_path: str | Path, record: dict[str, Any]) -> None:
    """Append one clip's record as a single JSON line. Thread-safe within a
    process (rendering can happen concurrently across a ThreadPoolExecutor).
    """
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"logged_at": time.time(), **record}
    line = json.dumps(payload, ensure_ascii=False, default=str)
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def read_records(ledger_path: str | Path) -> list[dict[str, Any]]:
    path = Path(ledger_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip a torn/corrupted last line rather than fail the whole read.
                continue
    return records


def _avg(values: Iterable[float]) -> float | None:
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 2) if values else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate quick, explainable stats across a set of records.

    This is descriptive bookkeeping, not a claim of predictive insight — it
    surfaces what the AI scorer *tends to* rate highly for this creator's
    own catalog so far, nothing more.
    """
    if not records:
        return {"clip_count": 0}

    by_content_type: dict[str, list[float]] = {}
    by_platform: dict[str, list[float]] = {}
    by_reframing: dict[str, list[float]] = {}
    for r in records:
        score = r.get("virality_score")
        if not isinstance(score, (int, float)):
            continue
        by_content_type.setdefault(str(r.get("content_type", "unknown")), []).append(score)
        by_platform.setdefault(str(r.get("platform", "unknown")), []).append(score)
        by_reframing.setdefault(str(r.get("reframing_strategy", "unknown")), []).append(score)

    def top(d: dict[str, list[float]]) -> list[dict[str, Any]]:
        rows = [{"key": k, "avg_score": _avg(v), "count": len(v)} for k, v in d.items()]
        return sorted(rows, key=lambda row: (row["avg_score"] or 0), reverse=True)

    return {
        "clip_count": len(records),
        "avg_virality_score": _avg(r.get("virality_score") for r in records),
        "by_content_type": top(by_content_type),
        "by_platform": top(by_platform),
        "by_reframing_strategy": top(by_reframing),
    }
