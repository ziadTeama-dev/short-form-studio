"""Structured observability primitives for production clip jobs."""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

_LOGGER = logging.getLogger("viralclips")


def configure_logging(level: str = "INFO") -> None:
    if _LOGGER.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.addHandler(handler)
    _LOGGER.setLevel(getattr(logging, level.upper(), logging.INFO))
    _LOGGER.propagate = False


def log_event(event: str, **fields: Any) -> None:
    payload = {"ts": time.time(), "event": event, **fields}
    _LOGGER.info(json.dumps(payload, ensure_ascii=False, default=str))


def new_job_id() -> str:
    return uuid.uuid4().hex


@dataclass
class StageTimer:
    job_id: str
    stage: str
    started_at: float = field(default_factory=time.monotonic)

    def finish(self, *, success: bool = True, **extra: Any) -> float:
        elapsed = time.monotonic() - self.started_at
        log_event(
            "stage_finished",
            job_id=self.job_id,
            stage=self.stage,
            success=success,
            duration_s=round(elapsed, 3),
            **extra,
        )
        return elapsed
