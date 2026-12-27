from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules.project_store import ProjectStore, ProjectStoreError


@dataclass
class FakeOptions:
    platform: str = "tiktok"
    model_name: str = "test-model"
    creator_brief: dict = field(default_factory=lambda: {"content_goal": "funny moments"})


def _prepared(tmp_path: Path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"synthetic-mp4-source-data")
    segment = {
        "source_candidate_id": 7,
        "start_time": 12.25,
        "end_time": 32.5,
        "title": "A test moment",
        "story_integrity_decision": "KEEP",
    }
    return SimpleNamespace(
        project_id=None,
        job_id="job-123",
        actual_video_path=source,
        transcript=[{"start": 12.0, "duration": 1.0, "text": "Hello"}],
        caption_transcript=[{"start": 12.0, "duration": 1.0, "text": "Hello"}],
        info={"title": "Source episode", "url": "https://example.test/video"},
        source_id="source-abc",
        duration=120.0,
        options=FakeOptions(),
        shot_boundaries=[0.0, 12.0, 33.0, 120.0],
        segments=[segment],
        has_audio=True,
    )


def test_project_store_persists_source_and_review_state_across_instances(tmp_path):
    store = ProjectStore(projects_root=tmp_path / "project-root")
    prepared = _prepared(tmp_path)
    project_id = store.save_prepared(prepared)

    assert len(project_id) == 32
    assert prepared.project_id == project_id
    stable_source = store.source_path_for(project_id)
    assert stable_source.read_bytes() == (tmp_path / "source.mp4").read_bytes()
    assert stable_source != prepared.actual_video_path.resolve()

    state = store.candidate_states(project_id)[1]
    assert state["included"] is True
    assert state["edited_start_time"] == pytest.approx(12.25)

    store.save_candidate_review_states(project_id, [{
        "index": 1,
        "segment": prepared.segments[0],
        "included": False,
        "start_time": 14.0,
        "end_time": 34.0,
        "transcript_override": [{"start": 14.0, "duration": 1.0, "text": "Corrected"}],
        "decision": "REJECT",
    }])

    reopened = ProjectStore(projects_root=tmp_path / "project-root")
    record = reopened.load_project(project_id)
    assert json.loads(record["transcript_json"])[0]["text"] == "Hello"
    assert record["source_title"] == "Source episode"
    state = reopened.candidate_states(project_id)[1]
    assert state["included"] is False
    assert state["edited_start_time"] == pytest.approx(14.0)
    assert state["edited_end_time"] == pytest.approx(34.0)
    assert state["decision"] == "REJECT"
    assert state["transcript_override"][0]["text"] == "Corrected"


def test_project_store_status_and_artifact_metadata(tmp_path):
    store = ProjectStore(projects_root=tmp_path / "project-root")
    prepared = _prepared(tmp_path)
    project_id = store.save_prepared(prepared)
    exported = tmp_path / "output_clip.mp4"
    exported.write_bytes(b"synthetic-export")
    missing_subtitle = tmp_path / "not-created.srt"

    store.record_render_results(project_id, [{
        "path": str(exported),
        "srt_path": str(missing_subtitle),
        "segment": SimpleNamespace(title="A test moment", start_time=14.0, end_time=34.0, source_candidate_id=7),
        "media_meta": {"qc": {"status": "PASS"}},
    }])

    record = store.load_project(project_id)
    assert record["status"] == "rendered"
    assert len(record["artifacts"]) == 1
    assert record["artifacts"][0]["kind"] == "mp4"
    assert json.loads(record["artifacts"][0]["metadata_json"])["qc"]["status"] == "PASS"
    assert store.list_projects()[0]["artifact_count"] == 1


def test_project_store_rejects_external_source_path(tmp_path):
    store = ProjectStore(projects_root=tmp_path / "project-root")
    project_id = store.save_prepared(_prepared(tmp_path))
    external = tmp_path / "outside.mp4"
    external.write_bytes(b"untrusted")
    with sqlite3.connect(store.db_path) as connection:
        connection.execute("UPDATE projects SET source_path=? WHERE id=?", (str(external), project_id))
    with pytest.raises(ProjectStoreError, match="outside this project's media directory"):
        store.source_path_for(project_id)


def test_project_store_rejects_invalid_ids_and_nonfinite_boundaries(tmp_path):
    store = ProjectStore(projects_root=tmp_path / "project-root")
    with pytest.raises(ProjectStoreError, match="Invalid project ID"):
        store.load_project("../../outside")

    project_id = store.save_prepared(_prepared(tmp_path))
    with pytest.raises(ProjectStoreError, match="boundaries"):
        store.save_candidate_review_states(project_id, [{
            "index": 1, "included": True, "start_time": float("nan"), "end_time": 20,
        }])


def test_project_store_round_trips_real_pipeline_models(tmp_path):
    from modules.gemini_analyzer import ViralSegment
    from modules.pipeline import PipelineOptions

    source = tmp_path / "real-model-source.mp4"
    source.write_bytes(b"valid-for-store-roundtrip")
    segment = ViralSegment(
        source_candidate_id=11, start_time=10, end_time=35,
        virality_score=91, hook_score=88, retention_score=84,
        emotional_score=75, value_score=80, visual_score=78,
        context_score=86, story_completeness_score=90, story_complete=True,
        shareability_score=87, title="A durable candidate", hook="A clear source hook",
        caption="A caption", cta="Follow for more", reason="Evidence-backed moment",
        story_integrity_decision="KEEP", story_integrity_issues=["minor_opening_gap"],
        boundary_repair_actions=["expanded_start_to_include_full_cue"],
        original_start_time=11.0, original_end_time=34.0,
    )
    prepared = SimpleNamespace(
        project_id=None, job_id="job-real-model", actual_video_path=source,
        transcript=[{"start": 10.0, "duration": 2.0, "text": "A source cue"}],
        caption_transcript=None,
        info={"title": "Typed model source", "url": None}, source_id="typed-source",
        duration=90.0, options=PipelineOptions(platform="youtube_shorts", creator_brief={"content_goal": "storytelling"}),
        shot_boundaries=[0.0, 10.0, 35.0, 90.0], segments=[segment], has_audio=False,
    )
    store = ProjectStore(projects_root=tmp_path / "typed-root")
    project_id = store.save_prepared(prepared)
    store.save_candidate_review_states(project_id, [{
        "index": 1,
        "segment": segment,
        "included": False,
        "start_time": 13.0,
        "end_time": 37.0,
        "transcript_override": [{"start": 13.0, "duration": 1.0, "text": "Corrected words"}],
        "edit_ranges": [{"start": 13.0, "end": 21.0}, {"start": 29.0, "end": 37.0}],
        "decision": "REJECT",
    }])
    loaded = store.load_project(project_id)
    stored_segment = ViralSegment.model_validate(json.loads(loaded["candidates"][0]["candidate_json"]))

    assert stored_segment.story_integrity_decision == "KEEP"
    assert stored_segment.story_integrity_issues == ["minor_opening_gap"]
    assert stored_segment.original_start_time == pytest.approx(11.0)
    assert json.loads(loaded["options_json"])["creator_brief"]["content_goal"] == "storytelling"
    stable_source = store.source_path_for(project_id)
    assert stable_source.read_bytes() == source.read_bytes()

    from modules.workspace import remove_workspace
    restored_job, _saved_record = store.restore_prepared(project_id, workspace_root=tmp_path / "temp-root")
    assert restored_job.actual_video_path == stable_source
    assert restored_job.workspace.is_dir()
    assert restored_job.project_id == project_id
    assert restored_job.segments[0].start_time == pytest.approx(13.0)
    assert restored_job.segments[0].end_time == pytest.approx(37.0)
    assert restored_job.segments[0].original_start_time == pytest.approx(11.0)
    assert restored_job.segments[0].transcript_override[0]["text"] == "Corrected words"
    assert restored_job.segments[0].edit_ranges == [
        {"start": 13.0, "end": 21.0}, {"start": 29.0, "end": 37.0},
    ]
    assert restored_job.options.creator_brief["content_goal"] == "storytelling"
    remove_workspace(restored_job.workspace)
    assert stable_source.is_file(), "Cleaning a job workspace must not delete the saved project source."


def test_delete_project_removes_metadata_and_source_but_not_output_file(tmp_path):
    store = ProjectStore(projects_root=tmp_path / "project-root")
    project_id = store.save_prepared(_prepared(tmp_path))
    source_path = store.source_path_for(project_id)
    output_file = tmp_path / "separate_export.mp4"
    output_file.write_bytes(b"published-export")

    store.delete_project(project_id)

    assert not source_path.exists()
    assert output_file.exists()
    assert store.list_projects() == []
    with pytest.raises(ProjectStoreError, match="Saved project not found"):
        store.load_project(project_id)


def test_project_store_migrates_v1_candidates_to_timeline_schema_v2(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE projects (id TEXT PRIMARY KEY)")
        connection.execute("CREATE TABLE candidates (project_id TEXT, candidate_index INTEGER, candidate_json TEXT)")
        connection.execute("PRAGMA user_version = 1")
    store = ProjectStore(db_path=db_path)
    with sqlite3.connect(db_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(candidates)").fetchall()}
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    assert "edit_ranges_json" in columns
    assert version == 2
    assert store.db_path == db_path.resolve()
