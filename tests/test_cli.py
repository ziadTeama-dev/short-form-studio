import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cli


def _fake_result(clip_count=2, title="Some Video"):
    return SimpleNamespace(
        job_id="job123", info={"title": title},
        clips=[SimpleNamespace(path=f"clip_{i}.mp4") for i in range(clip_count)],
        render_failures=[], shot_boundaries=[],
    )


class TestArgParsing(unittest.TestCase):
    def test_requires_one_source(self):
        parser = cli.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--api-key", "x"])

    def test_url_and_upload_mutually_exclusive(self):
        parser = cli.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--url", "https://x", "--upload", "a.mp4"])

    def test_defaults(self):
        parser = cli.build_arg_parser()
        args = parser.parse_args(["--url", "https://youtube.com/watch?v=x"])
        self.assertEqual(args.platform, "tiktok")
        self.assertFalse(args.tighten_pacing)
        self.assertFalse(args.no_normalize_loudness)
        self.assertEqual(args.content_goal, "balanced/automatic")
        self.assertEqual(args.preferred_language, "auto")
        self.assertFalse(args.speaker_intelligence)
        self.assertFalse(cli._options_from_args(args).speaker_intelligence_enabled)

    def test_agentic_video_is_an_explicit_cli_opt_in(self):
        parser = cli.build_arg_parser()
        default_args = parser.parse_args(["--url", "https://youtube.com/watch?v=x"])
        opted_in_args = parser.parse_args([
            "--url", "https://youtube.com/watch?v=x", "--agentic-video",
        ])
        self.assertFalse(default_args.agentic_video)
        self.assertTrue(opted_in_args.agentic_video)
        self.assertFalse(cli._options_from_args(default_args).agentic_video_enabled)
        self.assertTrue(cli._options_from_args(opted_in_args).agentic_video_enabled)

    def test_speaker_intelligence_is_an_explicit_cli_opt_in(self):
        parser = cli.build_arg_parser()
        default_args = parser.parse_args(["--url", "https://youtube.com/watch?v=x"])
        opted_in_args = parser.parse_args([
            "--url", "https://youtube.com/watch?v=x", "--speaker-intelligence",
        ])
        self.assertFalse(default_args.speaker_intelligence)
        self.assertTrue(opted_in_args.speaker_intelligence)
        self.assertFalse(cli._options_from_args(default_args).speaker_intelligence_enabled)
        self.assertTrue(cli._options_from_args(opted_in_args).speaker_intelligence_enabled)


class TestBatchFileParsing(unittest.TestCase):
    def test_skips_blank_lines_and_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sources.txt"
            p.write_text("https://youtube.com/watch?v=a\n\n# a comment\nhttps://youtube.com/watch?v=b\n")
            sources = cli._read_batch_file(p)
            self.assertEqual(sources, ["https://youtube.com/watch?v=a", "https://youtube.com/watch?v=b"])


class TestLooksLikeUrl(unittest.TestCase):
    def test_http_urls(self):
        self.assertTrue(cli._looks_like_url("https://youtube.com/watch?v=x"))
        self.assertTrue(cli._looks_like_url("http://youtu.be/x"))

    def test_local_paths_are_not_urls(self):
        self.assertFalse(cli._looks_like_url("/home/user/video.mp4"))
        self.assertFalse(cli._looks_like_url("video.mp4"))


class TestMainOrchestration(unittest.TestCase):
    def test_single_url_success_exits_zero(self):
        with patch.object(cli, "run_youtube", return_value=_fake_result(2)) as run_yt:
            code = cli.main(["--url", "https://youtube.com/watch?v=x", "--api-key", "k", "--quiet"])
        self.assertEqual(code, 0)
        run_yt.assert_called_once()

    def test_missing_api_key_errors_out(self):
        with self.assertRaises(SystemExit):
            cli.main(["--url", "https://youtube.com/watch?v=x"])

    def test_batch_with_one_failure_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp) / "sources.txt"
            batch.write_text("https://youtube.com/watch?v=a\nhttps://youtube.com/watch?v=b\n")

            def side_effect(source, api_key, options, on_progress=None):
                if source.endswith("a"):
                    return _fake_result(3)
                raise cli.PipelineError("simulated failure")

            with patch.object(cli, "run_youtube", side_effect=side_effect):
                code = cli.main(["--batch", str(batch), "--api-key", "k", "--quiet"])
        self.assertEqual(code, 1)

    def test_json_out_is_written_with_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "summary.json"
            with patch.object(cli, "run_youtube", return_value=_fake_result(4, title="My Clip Source")):
                cli.main([
                    "--url", "https://youtube.com/watch?v=x", "--api-key", "k",
                    "--quiet", "--json-out", str(out_path),
                ])
            data = json.loads(out_path.read_text())
            self.assertEqual(data["sources_ok"], 1)
            self.assertEqual(data["total_clips"], 4)
            self.assertEqual(data["results"][0]["title"], "My Clip Source")

    def test_upload_path_routes_to_run_upload_not_run_youtube(self):
        with patch.object(cli, "run_upload", return_value=_fake_result(1)) as run_up, \
             patch.object(cli, "run_youtube") as run_yt:
            cli.main(["--upload", "/tmp/video.mp4", "--api-key", "k", "--quiet"])
        run_up.assert_called_once()
        run_yt.assert_not_called()

    def test_options_flow_through_to_pipeline_options(self):
        captured = {}

        def capture(source, api_key, options, on_progress=None):
            captured["options"] = options
            return _fake_result(1)

        with patch.object(cli, "run_youtube", side_effect=capture):
            cli.main([
                "--url", "https://youtube.com/watch?v=x", "--api-key", "k", "--quiet",
                "--platform", "instagram", "--max-clips", "3", "--tighten-pacing",
                "--no-normalize-loudness", "--concurrency", "5",
                "--caption-debug", "--source-has-burned-captions",
            ])
        opts = captured["options"]
        self.assertEqual(opts.platform, "instagram")
        self.assertEqual(opts.max_clips, 3)
        self.assertTrue(opts.tighten_pacing)
        self.assertFalse(opts.normalize_loudness)
        self.assertEqual(opts.concurrency, 5)
        self.assertTrue(opts.caption_debug)
        self.assertTrue(opts.source_has_burned_captions)
        self.assertEqual(opts.creator_brief["content_goal"], "balanced/automatic")

    def test_visual_motion_discovery_can_be_opted_in_from_cli(self):
        args = cli.build_arg_parser().parse_args([
            "--url", "https://youtube.com/watch?v=x", "--api-key", "k",
            "--visual-motion-analysis",
        ])
        options = cli._options_from_args(args)
        assert options.visual_motion_analysis_enabled is True

    def test_creator_brief_options_flow_to_pipeline(self):
        args = cli.build_arg_parser().parse_args([
            "--url", "https://youtube.com/watch?v=x", "--api-key", "k",
            "--content-goal", "funny moments", "--preferred-language", "Egyptian Arabic",
            "--duration-min", "25", "--duration-max", "60",
            "--topics-include", "football, reactions", "--topics-avoid", "intro",
            "--creator-instruction", "Keep the payoff intact",
        ])
        options = cli._options_from_args(args)
        assert options.creator_brief["content_goal"] == "funny moments"
        assert options.creator_brief["language_preference"] == "Egyptian Arabic"
        assert options.creator_brief["preferred_duration_min"] == 25
        assert options.creator_brief["topics_include"] == ["football", "reactions"]
        assert options.creator_brief["topics_avoid"] == ["intro"]


if __name__ == "__main__":
    unittest.main()
