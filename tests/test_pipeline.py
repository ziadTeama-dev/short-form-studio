"""Tests for modules.pipeline orchestration logic.

These mock every network/AI/ffmpeg-heavy call (download, transcript
fetch, Gemini analysis, actual rendering) so what's under test is the
*sequencing and error handling* of the pipeline itself: does it call things
in the right order, does one failed clip not sink an otherwise-successful
job, does progress move forward, does a too-long video get rejected before
any expensive work happens.

Requires the project's normal dependencies (pydantic, yt-dlp,
youtube-transcript-api — see requirements.txt) to import
``modules.pipeline`` at all, since it transitively imports
``modules.gemini_analyzer`` / ``modules.youtube_handler``. That's expected:
this is an orchestration test, not a network test.
"""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules.video_processor import ProcessClipResult


def _fake_segment(idx: int, start=1.0, end=10.0):
    return SimpleNamespace(
        start_time=start, end_time=end, title=f"Clip {idx}",
        virality_score=80, content_type="podcast", reframing_strategy="smooth_face",
        caption_preset=None, caption_layout=None,
    )


class PipelineOrchestrationTestBase(unittest.TestCase):
    """Common patching for modules.pipeline's external dependencies."""

    def setUp(self):
        import modules.pipeline as pipeline
        self.pipeline = pipeline

        patches = {
            "get_video_info": MagicMock(return_value={"title": "Test Video", "duration": 120.0, "thumbnail": None, "uploader": "x", "view_count": 0}),
            "extract_video_id": MagicMock(return_value="abc123"),
            "get_transcript": MagicMock(return_value=[{"start": 0, "duration": 1, "text": "hi"}] * 5),
            "download_video": MagicMock(return_value="/tmp/fake_source.mp4"),
            "get_local_transcript": MagicMock(return_value=([{"start": 0, "duration": 1, "text": "hi", "words": []}] * 5, {"engine": "faster-whisper"})),
            "ensure_h264_mp4": MagicMock(side_effect=lambda p: str(p)),
            "validate_media_file": MagicMock(return_value={"duration": 120.0, "width": 1920, "height": 1080, "has_audio": True}),
            "detect_scene_cuts": MagicMock(return_value=[]),
            "build_shot_boundaries": MagicMock(return_value=[0.0, 120.0]),
            "sample_frames": MagicMock(return_value=[]),
            "analyze_transcript": MagicMock(return_value=[_fake_segment(1), _fake_segment(2)]),
            "analyze_visual_motion_events": MagicMock(return_value=[]),
            "resolve_caption_selection": MagicMock(return_value=("viral", "highlight_phrase")),
            "validate_rendered_clip": MagicMock(return_value={"duration": 9.0, "width": 1080, "height": 1920, "codec": "h264"}),
            "write_sidecar_captions": MagicMock(return_value={"srt": "clip.srt", "vtt": "clip.vtt"}),
            "extract_cover_frame": MagicMock(return_value="clip.cover.jpg"),
            "append_clip_record": MagicMock(),
            "create_workspace": MagicMock(return_value=Path("/tmp/fake_workspace")),
            "remove_workspace": MagicMock(),
            "make_output_filename": MagicMock(side_effect=lambda idx, sid, plat, job_id=None: f"clip_{idx}_{sid}_{plat}_{str(job_id or 'legacy')[:8]}.mp4"),
        }
        self._patchers = [patch.object(pipeline, name, mock) for name, mock in patches.items()]
        self.mocks = {name: p.start() for name, p in zip(patches.keys(), self._patchers)}
        self.addCleanup(lambda: [p.stop() for p in self._patchers])

        # process_clip is called with return_details=True and must return a
        # ProcessClipResult, not a MagicMock, since pipeline asserts the type.
        def fake_process_clip(*args, **kwargs):
            return ProcessClipResult(
                path=str(kwargs.get("output_path", args[1] if len(args) > 1 else "out.mp4")),
                start_time=kwargs.get("start_time", args[2] if len(args) > 2 else 1.0),
                end_time=kwargs.get("end_time", args[3] if len(args) > 3 else 10.0),
                duration=9.0, jump_cuts_applied=False, seconds_removed_by_pacing=0.0,
            )
        # process_clip's real signature is positional for output_path/start/end;
        # patch it directly on the pipeline module namespace.
        self.process_clip_mock = MagicMock(side_effect=self._make_process_clip_side_effect())
        self._pc_patcher = patch.object(pipeline, "process_clip", self.process_clip_mock)
        self._pc_patcher.start()
        self.addCleanup(self._pc_patcher.stop)

    def _make_process_clip_side_effect(self):
        def side_effect(input_path, output_path, start_time, end_time, **kwargs):
            return ProcessClipResult(
                path=str(output_path), start_time=start_time, end_time=end_time,
                duration=9.0, jump_cuts_applied=False, seconds_removed_by_pacing=0.0,
            )
        return side_effect


class TestRunYoutubeHappyPath(PipelineOrchestrationTestBase):
    def test_returns_pipeline_result_with_expected_clip_count(self):
        options = self.pipeline.PipelineOptions(concurrency=1, write_analytics=True)
        result = self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.assertEqual(len(result.clips), 2)
        self.assertEqual(result.render_failures, [])
        self.assertEqual(result.source_id, "abc123")

    def test_progress_callback_is_called_with_increasing_percentages(self):
        seen = []
        options = self.pipeline.PipelineOptions(concurrency=1)
        self.pipeline.run_youtube(
            "https://youtube.com/watch?v=abc123", "fake-key", options,
            on_progress=lambda pct, msg: seen.append(pct),
        )
        self.assertTrue(seen)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(seen[-1], 100)

    def test_workspace_is_always_cleaned_up(self):
        options = self.pipeline.PipelineOptions()
        self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.mocks["remove_workspace"].assert_called_once()

    def test_cached_youtube_source_is_copied_into_job_workspace_before_analysis(self):
        cached_source = Path("/tmp/youtube-cache/abc123.mp4")
        private_source = Path("/tmp/fake_workspace/source/source_abc123.mp4")
        with (
            patch.object(self.pipeline, "_find_cached_youtube_source", return_value=cached_source),
            patch.object(self.pipeline, "_copy_cached_youtube_source", return_value=private_source) as copy_source,
        ):
            self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123",
                "fake-key",
                self.pipeline.PipelineOptions(concurrency=1),
            )

        copy_source.assert_called_once_with(cached_source, Path("/tmp/fake_workspace"), "abc123")
        self.mocks["download_video"].assert_not_called()
        self.assertEqual(
            self.mocks["analyze_transcript"].call_args.kwargs["video_path"],
            private_source,
        )

    def test_invalid_url_raises_before_any_download(self):
        self.mocks["extract_video_id"].return_value = None
        with self.assertRaises(self.pipeline.PipelineError):
            self.pipeline.run_youtube("not a url", "fake-key", self.pipeline.PipelineOptions())
        self.mocks["download_video"].assert_not_called()

    def test_video_too_long_is_rejected_before_download(self):
        self.mocks["get_video_info"].return_value["duration"] = 999999
        with self.assertRaises(self.pipeline.PipelineError):
            self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", self.pipeline.PipelineOptions())
        self.mocks["download_video"].assert_not_called()

    def test_concurrent_rendering_still_returns_all_clips(self):
        self.mocks["analyze_transcript"].return_value = [_fake_segment(i) for i in range(1, 6)]
        options = self.pipeline.PipelineOptions(concurrency=4, max_clips=5)
        result = self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.assertEqual(len(result.clips), 5)

    def test_overview_frame_failure_degrades_to_transcript_and_shot_context(self):
        self.mocks["sample_frames"].side_effect = RuntimeError("synthetic frame decoder failure")
        options = self.pipeline.PipelineOptions(concurrency=1)
        result = self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.assertEqual(len(result.clips), 2)
        self.mocks["analyze_transcript"].assert_called_once()
        self.assertEqual(self.mocks["analyze_transcript"].call_args.kwargs["frame_paths"], [])

    def test_requested_clip_count_and_agentic_video_mode_reach_analyzer(self):
        options = self.pipeline.PipelineOptions(
            concurrency=1, max_clips=5, agentic_video_enabled=True,
        )
        self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        call = self.mocks["analyze_transcript"].call_args.kwargs
        self.assertEqual(call["max_clips"], 5)
        self.assertTrue(call["agentic_video_enabled"])

    def test_creator_brief_and_candidate_frame_workspace_flow_to_analyzer(self):
        brief = {
            "content_goal": "funny moments",
            "language_preference": "Egyptian Arabic",
            "topics_avoid": ["intros"],
        }
        options = self.pipeline.PipelineOptions(concurrency=1, creator_brief=brief)
        self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        call = self.mocks["analyze_transcript"].call_args.kwargs
        self.assertEqual(call["creator_brief"], brief)
        self.assertEqual(call["video_path"], Path("/tmp/fake_source.mp4"))
        self.assertTrue(str(call["candidate_frame_dir"]).endswith("analysis/candidate_frames"))


    def test_audio_event_signals_are_optional_and_forwarded_to_candidate_analysis(self):
        event = {
            "event_type": "energy_spike", "start_time": 20.0, "end_time": 20.5,
            "confidence": 0.7, "provenance": "signal_heuristic",
            "detector": "rms_window_heuristic_v1", "features": {"delta_db": 12.0},
        }
        with patch.object(self.pipeline, "analyze_audio_events", return_value=[event]) as detector:
            self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(concurrency=1, audio_event_analysis_enabled=True),
            )
        detector.assert_called_once()
        self.assertEqual(self.mocks["analyze_transcript"].call_args.kwargs["audio_events"], [event])

    def test_audio_event_analysis_can_be_disabled_without_blocking_pipeline(self):
        with patch.object(self.pipeline, "analyze_audio_events") as detector:
            self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(concurrency=1, audio_event_analysis_enabled=False),
            )
        detector.assert_not_called()
        self.assertEqual(self.mocks["analyze_transcript"].call_args.kwargs["audio_events"], [])

    def test_visual_motion_signals_are_optional_and_forwarded_to_candidate_analysis(self):
        event = {
            "event_type": "motion_spike", "start_time": 20.0, "end_time": 21.0,
            "confidence": 0.68, "provenance": "visual_signal_heuristic",
            "detector": "sparse_optical_flow_v1", "features": {"mean_flow_magnitude": 0.8},
        }
        with patch.object(self.pipeline, "analyze_visual_motion_events", return_value=[event]) as detector:
            self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(concurrency=1, visual_motion_analysis_enabled=True),
            )
        detector.assert_called_once()
        self.assertEqual(self.mocks["analyze_transcript"].call_args.kwargs["visual_events"], [event])

    def test_visual_motion_analysis_is_disabled_by_default_and_does_not_block_pipeline(self):
        with patch.object(self.pipeline, "analyze_visual_motion_events") as detector:
            self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(concurrency=1),
            )
        detector.assert_not_called()
        self.assertEqual(self.mocks["analyze_transcript"].call_args.kwargs["visual_events"], [])

    def test_auto_reframing_strategy_reaches_shared_render_path_with_ai_as_hint(self):
        options = self.pipeline.PipelineOptions(concurrency=1, reframing_override="auto")
        self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        kwargs = self.process_clip_mock.call_args_list[0].kwargs
        self.assertEqual(kwargs["reframing_strategy"], "auto")
        self.assertEqual(kwargs["reframing_hint"], "smooth_face")

    def test_speaker_intelligence_runs_once_and_reaches_each_auto_clip_render(self):
        turns = [
            {"start": 1.0, "end": 4.0, "speaker_id": "SPEAKER_00"},
            {"start": 5.0, "end": 8.0, "speaker_id": "SPEAKER_01"},
        ]
        metadata = {
            "model": "pyannote/speaker-diarization-community-1",
            "cache_hit": False, "device": "cpu", "speaker_count": 2, "turn_count": 2,
        }
        with patch("modules.speaker_intelligence.diarize_video", return_value=(turns, metadata)) as diarize:
            result = self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(
                    concurrency=1, speaker_intelligence_enabled=True,
                    reframing_override="auto",
                ),
            )
        diarize.assert_called_once()
        self.assertEqual(result.speaker_intelligence["status"], "ready")
        self.assertEqual(result.speaker_intelligence["speaker_count"], 2)
        self.assertEqual(len(self.process_clip_mock.call_args_list), 2)
        for call in self.process_clip_mock.call_args_list:
            self.assertEqual(call.kwargs["speaker_turns"], turns)

    def test_speaker_intelligence_diarization_failure_falls_back_without_failing_job(self):
        with patch(
            "modules.speaker_intelligence.diarize_video",
            side_effect=RuntimeError("missing gated model access"),
        ):
            result = self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(
                    concurrency=1, speaker_intelligence_enabled=True,
                    reframing_override="auto",
                ),
            )
        self.assertEqual(len(result.clips), 2)
        self.assertEqual(result.speaker_intelligence["status"], "fallback")
        self.assertIn("missing gated model access", result.speaker_intelligence["reason"])
        for call in self.process_clip_mock.call_args_list:
            self.assertEqual(call.kwargs["speaker_turns"], [])

    def test_speaker_intelligence_is_skipped_for_manual_framing_modes(self):
        with patch("modules.speaker_intelligence.diarize_video") as diarize:
            result = self.pipeline.run_youtube(
                "https://youtube.com/watch?v=abc123", "fake-key",
                self.pipeline.PipelineOptions(
                    concurrency=1, speaker_intelligence_enabled=True,
                    reframing_override="center",
                ),
            )
        diarize.assert_not_called()
        self.assertEqual(result.speaker_intelligence["status"], "skipped")
        for call in self.process_clip_mock.call_args_list:
            self.assertEqual(call.kwargs["speaker_turns"], [])

    def test_youtube_processing_continues_when_no_transcript_is_available(self):
        self.mocks["get_transcript"].return_value = []
        self.mocks["get_local_transcript"].side_effect = RuntimeError("no speech detected")
        options = self.pipeline.PipelineOptions(concurrency=1)
        result = self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.assertEqual(len(result.clips), 2)
        call = self.mocks["analyze_transcript"].call_args.kwargs
        self.assertEqual(call["transcript_data"], [])
        self.assertTrue(call["shot_boundaries"])

    def test_upload_without_audio_or_transcript_uses_visual_first_path(self):
        import tempfile
        self.mocks["validate_media_file"].return_value = {
            "duration": 120.0, "width": 1920, "height": 1080, "has_audio": False,
        }
        self.mocks["get_local_transcript"].side_effect = RuntimeError("no audio stream")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "silent.mp4"
            source.write_bytes(b"synthetic fixture bytes")
            options = self.pipeline.PipelineOptions(concurrency=1)
            result = self.pipeline.run_upload(source, "fake-key", options)
        self.assertEqual(len(result.clips), 2)
        self.assertEqual(self.mocks["analyze_transcript"].call_args.kwargs["transcript_data"], [])


class TestRenderFailureHandling(PipelineOrchestrationTestBase):
    def test_one_failing_clip_does_not_sink_the_whole_job(self):
        self.mocks["analyze_transcript"].return_value = [_fake_segment(1), _fake_segment(2)]

        call_count = {"n": 0}

        def flaky(input_path, output_path, start_time, end_time, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("simulated ffmpeg failure")
            return ProcessClipResult(
                path=str(output_path), start_time=start_time, end_time=end_time,
                duration=9.0, jump_cuts_applied=False, seconds_removed_by_pacing=0.0,
            )

        self.process_clip_mock.side_effect = flaky
        options = self.pipeline.PipelineOptions(concurrency=1)
        result = self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.assertEqual(len(result.clips), 1)
        self.assertEqual(len(result.render_failures), 1)
        self.assertIn("simulated ffmpeg failure", result.render_failures[0])

    def test_all_clips_failing_raises_pipeline_error(self):
        self.process_clip_mock.side_effect = RuntimeError("boom")
        with self.assertRaises(self.pipeline.PipelineError):
            self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", self.pipeline.PipelineOptions())

    def test_sidecar_failure_does_not_fail_the_clip(self):
        self.mocks["write_sidecar_captions"].side_effect = RuntimeError("disk full")
        options = self.pipeline.PipelineOptions(concurrency=1)
        result = self.pipeline.run_youtube("https://youtube.com/watch?v=abc123", "fake-key", options)
        self.assertEqual(len(result.clips), 2)
        self.assertIsNone(result.clips[0].srt_path)


class TestRunUpload(PipelineOrchestrationTestBase):
    def test_happy_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "some_upload.mp4"
            source.write_bytes(b"synthetic fixture bytes")
            options = self.pipeline.PipelineOptions(concurrency=1)
            result = self.pipeline.run_upload(source, "fake-key", options)
        self.assertEqual(len(result.clips), 2)
        self.assertEqual(result.info["uploader"], "Local Upload")

    def test_missing_file_raises(self):
        with patch.object(Path, "exists", return_value=False):
            with self.assertRaises(self.pipeline.PipelineError):
                self.pipeline.run_upload("/tmp/does_not_exist.mp4", "fake-key", self.pipeline.PipelineOptions())

    def test_missing_api_key_fails_before_workspace_or_download(self):
        with self.assertRaisesRegex(self.pipeline.PipelineError, "Gemini API key is required"):
            self.pipeline.run_upload("/tmp/does_not_exist.mp4", "  ", self.pipeline.PipelineOptions())
        self.mocks["create_workspace"].assert_not_called()

    def test_unsupported_extension_is_rejected_before_transcription(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "not_a_video.txt"
            source.write_text("not a video")
            with self.assertRaisesRegex(self.pipeline.PipelineError, "Unsupported video file extension"):
                self.pipeline.run_upload(source, "fake-key", self.pipeline.PipelineOptions())
        self.mocks["get_local_transcript"].assert_not_called()
        self.mocks["remove_workspace"].assert_called_once()

    def test_configured_upload_size_limit_is_enforced_before_copy_and_transcription(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "oversized.mp4"
            with source.open("wb") as file:
                file.write(b"x" * (1024 * 1024 + 1))
            with patch.object(self.pipeline, "MAX_UPLOAD_SIZE_MB", 1):
                with self.assertRaisesRegex(self.pipeline.PipelineError, "configured upload limit is 1 MB"):
                    self.pipeline.run_upload(source, "fake-key", self.pipeline.PipelineOptions())
        self.mocks["get_local_transcript"].assert_not_called()
        self.mocks["remove_workspace"].assert_called_once()


if __name__ == "__main__":
    unittest.main()


def test_render_uses_candidate_local_transcript_override_for_burned_captions_and_sidecars():
    import modules.pipeline as pipeline
    from modules.platforms import get_platform_profile

    original = [{"start": 1.0, "duration": 0.4, "text": "wrong"}]
    corrected = [{"start": 1.0, "duration": 0.4, "text": "correct"}]
    segment = _fake_segment(91, start=1.0, end=10.0)
    segment.transcript_override = corrected
    result = ProcessClipResult(
        path="unused.mp4", start_time=1.0, end_time=10.0, duration=9.0,
        jump_cuts_applied=False, seconds_removed_by_pacing=0.0,
    )
    with patch.object(pipeline, "process_clip", return_value=result) as process_mock, \
         patch.object(pipeline, "validate_rendered_clip", return_value={"duration": 9.0, "width": 1080, "height": 1920, "codec": "h264"}), \
         patch.object(pipeline, "write_sidecar_captions", return_value={"srt": "captions.srt", "vtt": "captions.vtt"}) as sidecar_mock, \
         patch.object(pipeline, "make_output_filename", return_value="transcript-override-test.mp4"):
        clip = pipeline._render_one_clip(
            job_id="test-job", idx=1, segment=segment,
            actual_video_path=Path("unused-source.mp4"), transcript_for_render=original,
            shot_boundaries=[0.0, 120.0], source_id="source",
            options=pipeline.PipelineOptions(export_subtitles=True, export_thumbnail=False),
            platform_profile=get_platform_profile("tiktok"),
        )
    assert process_mock.call_args.kwargs["transcript"] == corrected
    sidecar_mock.assert_called_once()
    assert sidecar_mock.call_args.args[:3] == (corrected, 1.0, 10.0)
    assert sidecar_mock.call_args.args[3] == Path(clip.path)
    assert original[0]["text"] == "wrong"


def test_sidecar_transcript_uses_output_timeline_after_jump_cuts(tmp_path):
    import modules.pipeline as pipeline
    from modules.edit_timeline import EditDecisionList
    from modules.platforms import get_platform_profile

    transcript = [
        {"start": 11.0, "duration": 0.5, "text": "before"},
        {"start": 15.0, "duration": 0.5, "text": "removed"},
        {"start": 17.0, "duration": 0.5, "text": "after"},
    ]
    edl = EditDecisionList.from_kept_ranges(10.0, 20.0, [(0.0, 4.0), (6.0, 10.0)])
    result = ProcessClipResult(
        path="unused.mp4", start_time=10.0, end_time=20.0, duration=8.0,
        jump_cuts_applied=True, seconds_removed_by_pacing=2.0, edit_timeline=edl,
    )
    output_dir = tmp_path / "out"
    with patch.object(pipeline, "OUTPUT_DIR", output_dir), \
         patch.object(pipeline, "process_clip", return_value=result), \
         patch.object(pipeline, "validate_rendered_clip", return_value={"duration": 8.0, "width": 1080, "height": 1920, "codec": "h264"}), \
         patch.object(pipeline, "write_sidecar_captions", return_value={"srt": "captions.srt", "vtt": "captions.vtt"}) as sidecar_mock, \
         patch.object(pipeline, "make_output_filename", return_value="edl-sidecar-test.mp4"):
        clip = pipeline._render_one_clip(
            job_id="test-edl", idx=1, segment=_fake_segment(95, start=10.0, end=20.0),
            actual_video_path=Path("unused-source.mp4"), transcript_for_render=transcript,
            shot_boundaries=[0.0, 120.0], source_id="source",
            options=pipeline.PipelineOptions(export_subtitles=True, export_thumbnail=False),
            platform_profile=get_platform_profile("tiktok"),
        )
    mapped_cues, output_start, output_end, _ = sidecar_mock.call_args.args
    assert [row["text"] for row in mapped_cues] == ["before", "after"]
    assert [row["start"] for row in mapped_cues] == [1.0, 5.0]
    assert output_start == 0.0
    assert output_end == 8.0
    assert clip.edit_timeline_path and Path(clip.edit_timeline_path).is_file()


def test_scene_cut_results_are_reused_across_retries(tmp_path):
    import modules.pipeline as pipeline

    source = tmp_path / "source.mp4"
    source.write_bytes(b"same-source-bytes")
    cache_root = tmp_path / "cache"
    with (
        patch.object(pipeline, "CACHE_DIR", cache_root),
        patch.object(pipeline, "detect_scene_cuts", return_value=[12.5, 27.0]) as detector,
    ):
        first = pipeline._cached_scene_cuts(source, "stable-source-id", 60.0)
        second = pipeline._cached_scene_cuts(source, "stable-source-id", 60.0)

    assert first == [12.5, 27.0]
    assert second == first
    detector.assert_called_once()
