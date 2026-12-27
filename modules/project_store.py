"""Local, resumable project persistence for the Streamlit editor.

The project database contains editing metadata and user decisions, while source
media is kept in a per-project directory outside disposable job workspaces.
No API keys or external credentials are persisted here.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from config import PROJECTS_DIR


_PROJECT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SCHEMA_VERSION = 2


class ProjectStoreError(RuntimeError):
    """Raised when a saved project is missing or cannot be safely restored."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False)


def _segment_payload(segment: Any) -> dict[str, Any]:
    if isinstance(segment, dict):
        return dict(segment)
    if hasattr(segment, "model_dump"):
        return segment.model_dump(mode="json")
    if dataclasses.is_dataclass(segment):
        return dataclasses.asdict(segment)
    if hasattr(segment, "__dict__"):
        return {key: value for key, value in vars(segment).items() if not key.startswith("_")}
    raise TypeError(f"Unsupported candidate type: {type(segment).__name__}")


def _options_payload(options: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(options):
        return dataclasses.asdict(options)
    if hasattr(options, "model_dump"):
        return options.model_dump(mode="json")
    if isinstance(options, dict):
        return dict(options)
    raise TypeError(f"Unsupported pipeline options type: {type(options).__name__}")


class ProjectStore:
    """Small SQLite-backed store with durable source media and review state."""

    def __init__(self, db_path: str | Path | None = None, *, projects_root: str | Path | None = None):
        if projects_root is not None:
            root = Path(projects_root).expanduser().resolve()
            self.db_path = Path(db_path).expanduser().resolve() if db_path else root / "projects.sqlite3"
        elif db_path is not None:
            self.db_path = Path(db_path).expanduser().resolve()
            root = self.db_path.parent
        else:
            root = Path(PROJECTS_DIR).expanduser().resolve()
            self.db_path = root / "projects.sqlite3"
        self.root = root
        self.media_root = self.root / "media"
        self.root.mkdir(parents=True, exist_ok=True)
        self.media_root.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def _connection(self):
        """Commit or roll back explicitly and always release the SQLite handle."""
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version < 1:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS projects (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        job_id TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        source_title TEXT NOT NULL,
                        source_url TEXT,
                        duration REAL NOT NULL,
                        platform TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        options_json TEXT NOT NULL,
                        transcript_json TEXT NOT NULL,
                        caption_transcript_json TEXT,
                        info_json TEXT NOT NULL,
                        shot_boundaries_json TEXT NOT NULL,
                        has_audio INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        last_opened_at TEXT,
                        schema_version INTEGER NOT NULL DEFAULT 1
                    );
                    CREATE INDEX IF NOT EXISTS idx_projects_updated_at ON projects(updated_at DESC);
                    CREATE TABLE IF NOT EXISTS candidates (
                        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                        candidate_index INTEGER NOT NULL,
                        candidate_json TEXT NOT NULL,
                        included INTEGER NOT NULL DEFAULT 1,
                        edited_start_time REAL NOT NULL,
                        edited_end_time REAL NOT NULL,
                        transcript_override_json TEXT,
                        decision TEXT NOT NULL DEFAULT 'PENDING',
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (project_id, candidate_index)
                    );
                    CREATE TABLE IF NOT EXISTS artifacts (
                        artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                        candidate_index INTEGER,
                        kind TEXT NOT NULL,
                        path TEXT NOT NULL,
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_artifacts_project ON artifacts(project_id, created_at DESC);
                    """
                )
                connection.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (1, _now()),
                )
                connection.execute("PRAGMA user_version = 1")
            if version < 2:
                # Version 2 adds persistent, non-destructive internal timeline edits.
                candidate_columns = {
                    row["name"] for row in connection.execute("PRAGMA table_info(candidates)").fetchall()
                }
                if "edit_ranges_json" not in candidate_columns:
                    connection.execute("ALTER TABLE candidates ADD COLUMN edit_ranges_json TEXT")
                connection.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (2, _now()),
                )
                connection.execute("PRAGMA user_version = 2")
            if version > _SCHEMA_VERSION:
                raise ProjectStoreError(
                    f"Project database schema version {version} is newer than supported version {_SCHEMA_VERSION}."
                )

    @staticmethod
    def _validate_id(project_id: str) -> str:
        value = str(project_id or "")
        if not _PROJECT_ID_RE.fullmatch(value):
            raise ProjectStoreError("Invalid project ID.")
        return value

    def _project_media_dir(self, project_id: str) -> Path:
        project_id = self._validate_id(project_id)
        candidate = (self.media_root / project_id).resolve()
        if not candidate.is_relative_to(self.media_root.resolve()):
            raise ProjectStoreError("Project media path escapes the local project directory.")
        return candidate

    def _copy_source(self, project_id: str, source_path: str | Path) -> Path:
        source = Path(source_path).expanduser().resolve()
        if not source.is_file() or source.stat().st_size <= 0:
            raise ProjectStoreError("The analyzed source video is missing or empty; it cannot be saved as a resumable project.")
        destination_dir = self._project_media_dir(project_id) / "source"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / "source.mp4"
        if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
            temporary = destination_dir / f"source.{uuid4().hex}.partial"
            try:
                shutil.copy2(source, temporary)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        return destination.resolve()

    def save_prepared(self, prepared: Any, *, name: str | None = None) -> str:
        """Persist a PreparedJob and seed candidate review rows without API secrets."""
        project_id = getattr(prepared, "project_id", None) or uuid4().hex
        project_id = self._validate_id(project_id)
        source_path = self._copy_source(project_id, prepared.actual_video_path)
        info = dict(prepared.info or {})
        options = _options_payload(prepared.options)
        source_title = str(info.get("title") or options.get("title") or "Untitled video")[:240]
        project_name = str(name or source_title or "Untitled project")[:240]
        source_url = info.get("url")
        if source_url is not None:
            source_url = str(source_url)[:2000]
        now = _now()
        with self._connection() as connection:
            existing = connection.execute("SELECT created_at FROM projects WHERE id = ?", (project_id,)).fetchone()
            created_at = existing["created_at"] if existing else now
            connection.execute(
                """INSERT INTO projects (
                    id, name, status, job_id, source_id, source_title, source_url, duration,
                    platform, source_path, options_json, transcript_json, caption_transcript_json,
                    info_json, shot_boundaries_json, has_audio, created_at, updated_at, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name, status=CASE WHEN projects.status='rendered' THEN projects.status ELSE excluded.status END,
                    job_id=excluded.job_id, source_id=excluded.source_id, source_title=excluded.source_title,
                    source_url=excluded.source_url, duration=excluded.duration, platform=excluded.platform,
                    source_path=excluded.source_path, options_json=excluded.options_json,
                    transcript_json=excluded.transcript_json, caption_transcript_json=excluded.caption_transcript_json,
                    info_json=excluded.info_json, shot_boundaries_json=excluded.shot_boundaries_json,
                    has_audio=excluded.has_audio, updated_at=excluded.updated_at, schema_version=excluded.schema_version
                """,
                (
                    project_id, project_name, "review_pending", str(prepared.job_id),
                    str(prepared.source_id), source_title, source_url, float(prepared.duration),
                    str(getattr(prepared.options, "platform", options.get("platform", "tiktok"))),
                    str(source_path), _json(options), _json(prepared.transcript or []),
                    None if prepared.caption_transcript is None else _json(prepared.caption_transcript),
                    _json(info), _json(list(prepared.shot_boundaries or [])), int(bool(prepared.has_audio)),
                    created_at, now, _SCHEMA_VERSION,
                ),
            )
            for index, segment in enumerate(prepared.segments or [], start=1):
                payload = _segment_payload(segment)
                start = float(payload.get("start_time", 0.0))
                end = float(payload.get("end_time", start))
                connection.execute(
                    """INSERT OR IGNORE INTO candidates (
                        project_id, candidate_index, candidate_json, included, edited_start_time,
                        edited_end_time, transcript_override_json, decision, updated_at
                    ) VALUES (?, ?, ?, 1, ?, ?, NULL, 'PENDING', ?)""",
                    (project_id, index, _json(payload), start, end, now),
                )
        try:
            prepared.project_id = project_id
        except Exception:
            pass
        return project_id

    def list_projects(self, *, limit: int = 20) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(int(limit), 100))
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT p.id, p.name, p.status, p.source_title, p.source_path, p.duration,
                          p.platform, p.updated_at, p.last_opened_at,
                          (SELECT COUNT(*) FROM candidates c WHERE c.project_id=p.id) AS candidate_count,
                          (SELECT COUNT(*) FROM artifacts a WHERE a.project_id=p.id) AS artifact_count
                   FROM projects p ORDER BY p.updated_at DESC LIMIT ?""",
                (bounded_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def load_project(self, project_id: str) -> dict[str, Any]:
        project_id = self._validate_id(project_id)
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                raise ProjectStoreError("Saved project not found.")
            candidate_rows = connection.execute(
                "SELECT * FROM candidates WHERE project_id = ? ORDER BY candidate_index", (project_id,)
            ).fetchall()
            artifact_rows = connection.execute(
                "SELECT * FROM artifacts WHERE project_id = ? ORDER BY created_at DESC", (project_id,)
            ).fetchall()
        data = dict(row)
        data["candidates"] = [dict(item) for item in candidate_rows]
        data["artifacts"] = [dict(item) for item in artifact_rows]
        return data

    def source_path_for(self, project_id: str) -> Path:
        project_id = self._validate_id(project_id)
        data = self.load_project(project_id)
        source = Path(data["source_path"]).expanduser().resolve()
        project_media = self._project_media_dir(project_id).resolve()
        if not source.is_relative_to(project_media):
            raise ProjectStoreError("Saved source path is outside this project's media directory.")
        if not source.is_file() or source.stat().st_size <= 0:
            raise ProjectStoreError("The saved source media is missing. The project metadata is still available, but the draft cannot be resumed until the source is restored.")
        return source

    def candidate_states(self, project_id: str) -> dict[int, dict[str, Any]]:
        data = self.load_project(project_id)
        states: dict[int, dict[str, Any]] = {}
        for row in data["candidates"]:
            item = dict(row)
            item["included"] = bool(item["included"])
            try:
                item["transcript_override"] = json.loads(item["transcript_override_json"]) if item["transcript_override_json"] else None
            except (TypeError, json.JSONDecodeError):
                item["transcript_override"] = None
            try:
                item["edit_ranges"] = json.loads(item.get("edit_ranges_json") or "[]")
                if not isinstance(item["edit_ranges"], list):
                    item["edit_ranges"] = []
            except (TypeError, json.JSONDecodeError):
                item["edit_ranges"] = []
            states[int(item["candidate_index"])] = item
        return states

    def restore_prepared(self, project_id: str, *, workspace_root: str | Path) -> tuple[Any, dict[str, Any]]:
        """Rebuild an editable PreparedJob without re-running download or analysis."""
        # Local imports keep the persistence layer usable for lightweight tests
        # and avoid a module-import cycle with the shared pipeline.
        from dataclasses import fields as dataclass_fields
        from modules.gemini_analyzer import ViralSegment
        from modules.pipeline import PipelineOptions, PreparedJob
        from modules.workspace import create_workspace, remove_workspace

        project = self.load_project(project_id)
        source_path = self.source_path_for(project_id)
        options_data = json.loads(project["options_json"] or "{}")
        allowed_options = {item.name for item in dataclass_fields(PipelineOptions)}
        options = PipelineOptions(**{key: value for key, value in options_data.items() if key in allowed_options})
        segments = []
        for row in project["candidates"]:
            try:
                segment = ViralSegment.model_validate(json.loads(row["candidate_json"]))
                segment = segment.model_copy(update={
                    "start_time": float(row["edited_start_time"]),
                    "end_time": float(row["edited_end_time"]),
                })
                try:
                    saved_ranges = json.loads(row.get("edit_ranges_json") or "[]")
                except (TypeError, json.JSONDecodeError):
                    saved_ranges = []
                if isinstance(saved_ranges, list) and saved_ranges:
                    segment = segment.model_copy(update={"edit_ranges": saved_ranges})
                if row.get("transcript_override_json"):
                    try:
                        override = json.loads(row["transcript_override_json"])
                    except (TypeError, json.JSONDecodeError):
                        override = None
                    if override:
                        segment = segment.model_copy(update={"transcript_override": override})
                segments.append(segment)
            except Exception as exc:
                raise ProjectStoreError(
                    f"Saved candidate #{row.get('candidate_index', '?')} cannot be restored: {exc}"
                ) from exc

        workspace = create_workspace(workspace_root)
        try:
            prepared = PreparedJob(
                job_id=uuid4().hex,
                workspace=workspace,
                actual_video_path=source_path,
                transcript=json.loads(project["transcript_json"] or "[]"),
                caption_transcript=(json.loads(project["caption_transcript_json"])
                                    if project.get("caption_transcript_json") else None),
                info=json.loads(project["info_json"] or "{}"),
                source_id=str(project["source_id"]),
                duration=float(project["duration"]),
                options=options,
                shot_boundaries=json.loads(project["shot_boundaries_json"] or "[]"),
                segments=segments,
                has_audio=bool(project.get("has_audio", 1)),
                project_id=project_id,
            )
        except Exception:
            remove_workspace(workspace)
            raise
        self.mark_opened(project_id)
        return prepared, project

    def save_candidate_review_states(self, project_id: str, states: Iterable[dict[str, Any]]) -> None:
        project_id = self._validate_id(project_id)
        now = _now()
        with self._connection() as connection:
            exists = connection.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
            if exists is None:
                raise ProjectStoreError("Cannot save review decisions for a missing project.")
            for state in states:
                index = int(state["index"])
                if index < 1:
                    raise ProjectStoreError("Candidate index must be positive.")
                start = float(state["start_time"])
                end = float(state["end_time"])
                if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and end >= start):
                    raise ProjectStoreError("Candidate review boundaries must be finite and ordered.")
                override = state.get("transcript_override")
                decision = str(state.get("decision") or ("KEEP" if state.get("included") else "REJECT"))[:40]
                edit_ranges = state.get("edit_ranges") or []
                # Validate and normalize persisted source ranges before storing.
                if edit_ranges:
                    from modules.timeline_editor import validate_ranges
                    edit_ranges = validate_ranges(edit_ranges, start, end, min_total_seconds=0.01)
                cursor = connection.execute(
                    """UPDATE candidates SET included=?, edited_start_time=?, edited_end_time=?,
                               transcript_override_json=?, edit_ranges_json=?, decision=?, updated_at=?
                       WHERE project_id=? AND candidate_index=?""",
                    (
                        int(bool(state.get("included"))), start, end,
                        _json(override) if override else None,
                        _json(edit_ranges) if edit_ranges else None,
                        decision, now, project_id, index,
                    ),
                )
                if cursor.rowcount == 0:
                    segment = state.get("segment")
                    if segment is None:
                        raise ProjectStoreError(f"Candidate {index} does not exist in this project.")
                    payload = _segment_payload(segment)
                    connection.execute(
                        """INSERT INTO candidates(project_id, candidate_index, candidate_json, included,
                                   edited_start_time, edited_end_time, transcript_override_json, edit_ranges_json,
                                   decision, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            project_id, index, _json(payload), int(bool(state.get("included"))),
                            start, end, _json(override) if override else None,
                            _json(edit_ranges) if edit_ranges else None, decision, now,
                        ),
                    )
            connection.execute("UPDATE projects SET updated_at=? WHERE id=?", (now, project_id))

    def mark_opened(self, project_id: str) -> None:
        project_id = self._validate_id(project_id)
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE projects SET last_opened_at=?, updated_at=? WHERE id=?",
                (_now(), _now(), project_id),
            )
            if cursor.rowcount == 0:
                raise ProjectStoreError("Saved project not found.")

    def set_status(self, project_id: str, status: str) -> None:
        project_id = self._validate_id(project_id)
        allowed = {"review_pending", "rendering", "rendered", "render_failed", "closed"}
        if status not in allowed:
            raise ProjectStoreError(f"Unsupported project status: {status}")
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE projects SET status=?, updated_at=? WHERE id=?", (status, _now(), project_id)
            )
            if cursor.rowcount == 0:
                raise ProjectStoreError("Saved project not found.")

    def record_render_results(self, project_id: str, results: Iterable[dict[str, Any]]) -> None:
        project_id = self._validate_id(project_id)
        rows = list(results)
        now = _now()
        saved = 0
        with self._connection() as connection:
            for item in rows:
                segment = item.get("segment")
                metadata = {
                    "title": getattr(segment, "title", "") if segment is not None else "",
                    "start_time": getattr(segment, "start_time", None) if segment is not None else None,
                    "end_time": getattr(segment, "end_time", None) if segment is not None else None,
                    "source_candidate_id": getattr(segment, "source_candidate_id", None) if segment is not None else None,
                    "qc": (item.get("media_meta") or {}).get("qc", {}),
                }
                for kind, key in (
                    ("mp4", "path"), ("srt", "srt_path"), ("vtt", "vtt_path"),
                    ("thumbnail", "thumbnail_path"), ("edit_timeline", "edit_timeline_path"),
                ):
                    value = item.get(key)
                    if not value:
                        continue
                    path = Path(value).expanduser().resolve()
                    if not path.is_file():
                        continue
                    connection.execute(
                        "INSERT INTO artifacts(project_id, candidate_index, kind, path, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (project_id, None, kind, str(path), _json(metadata), now),
                    )
                    saved += 1
            status = "rendered" if saved else "render_failed"
            connection.execute("UPDATE projects SET status=?, updated_at=? WHERE id=?", (status, now, project_id))

    def delete_project(self, project_id: str) -> None:
        """Delete project metadata and its private source copy, but not exported files."""
        project_id = self._validate_id(project_id)
        media_dir = self._project_media_dir(project_id)
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            if cursor.rowcount == 0:
                raise ProjectStoreError("Saved project not found.")
        if media_dir.exists():
            shutil.rmtree(media_dir)


__all__ = ["ProjectStore", "ProjectStoreError"]
