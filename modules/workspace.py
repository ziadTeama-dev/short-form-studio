"""Isolated, disposable workspace management for concurrent clip jobs."""
from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4


SUBDIRS = ("source", "audio", "transcript", "analysis", "candidates", "renders", "metadata")


def create_workspace(root: str | Path) -> Path:
    base = Path(root)
    job = base / "jobs" / uuid4().hex
    for name in SUBDIRS:
        (job / name).mkdir(parents=True, exist_ok=True)
    return job


def remove_workspace(job: str | Path) -> None:
    path = Path(job)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
