#!/usr/bin/env python3
"""Headless batch CLI for the clip engine.

The Streamlit app is great for one video at a time with a human watching.
This is for the other half of "best clipping tool in the world": running
against a queue of videos unattended (cron, a worker process, a CI job)
without anyone clicking through a browser.

Examples
--------
Single YouTube video:
    python cli.py --url https://youtube.com/watch?v=XXXX --api-key $GEMINI_API_KEY

A local file:
    python cli.py --upload ./podcast_episode.mp4 --api-key $GEMINI_API_KEY --title "Ep. 42"

A batch of many sources in one run (one YouTube URL or local file path per
line in a text file; blank lines and '#' comments are skipped):
    python cli.py --batch sources.txt --api-key $GEMINI_API_KEY --platform tiktok --max-clips 4

Exit code is 0 only if every source in the run produced at least one clip;
a per-source summary and a machine-readable JSON summary are always printed
so a calling script can inspect partial success without parsing prose.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from config import DEFAULT_GEMINI_MODEL, MAX_CLIPS_TO_GENERATE, RENDER_CONCURRENCY
from modules.observability import configure_logging
from modules.pipeline import PipelineError, PipelineOptions, run_upload, run_youtube
from modules.platforms import PLATFORM_PROFILES


def _looks_like_url(value: str) -> bool:
    return value.strip().lower().startswith(("http://", "https://"))


def _read_batch_file(path: Path) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def _print_progress(source_label: str) -> None:
    def _cb(pct: int, message: str) -> None:
        print(f"  [{source_label}] {pct:3d}% — {message}", flush=True)
    return _cb


def _options_from_args(args: argparse.Namespace) -> PipelineOptions:
    creator_brief = {
        "content_goal": args.content_goal,
        "audience_subject": args.creator_audience,
        "language_preference": args.preferred_language,
        "preferred_duration_min": args.duration_min,
        "preferred_duration_max": args.duration_max,
        "energy_tone": args.energy_tone,
        "audience_level": args.audience_level,
        "creator_style_guide": args.creator_style_guide,
        "profanity_policy": args.profanity_policy,
        "topics_include": [item.strip() for item in args.topics_include.split(",") if item.strip()],
        "topics_avoid": [item.strip() for item in args.topics_avoid.split(",") if item.strip()],
        "instruction": args.creator_instruction,
    }
    return PipelineOptions(
        platform=args.platform,
        max_clips=args.max_clips,
        model_name=args.model,
        add_captions=not args.no_captions,
        caption_preset=args.caption_preset,
        caption_theme=args.caption_theme,
        caption_layout=args.caption_layout,
        caption_language=args.caption_language,
        caption_debug=args.caption_debug,
        reframing_override=args.reframing,
        normalize_loudness=not args.no_normalize_loudness,
        tighten_pacing=args.tighten_pacing,
        clean_audio=args.clean_audio,
        audio_event_analysis_enabled=not args.no_audio_event_analysis,
        agentic_video_enabled=args.agentic_video,
        speaker_intelligence_enabled=args.speaker_intelligence,
        visual_motion_analysis_enabled=args.visual_motion_analysis,
        export_subtitles=not args.no_subtitles,
        export_thumbnail=not args.no_thumbnail,
        concurrency=args.concurrency,
        write_analytics=not args.no_analytics,
        local_language=args.local_language,
        source_has_burned_captions=args.source_has_burned_captions,
        title=args.title,
        creator_brief=creator_brief,
    )


def _process_one(source: str, api_key: str, options: PipelineOptions, quiet: bool) -> dict[str, Any]:
    label = source if len(source) <= 60 else source[:57] + "..."
    started = time.time()
    on_progress = None if quiet else _print_progress(label)
    try:
        if _looks_like_url(source):
            result = run_youtube(source, api_key, options, on_progress=on_progress)
        else:
            result = run_upload(source, api_key, options, on_progress=on_progress)
        return {
            "source": source,
            "ok": True,
            "job_id": result.job_id,
            "title": result.info.get("title"),
            "clip_count": len(result.clips),
            "clip_paths": [c.path for c in result.clips],
            "render_failures": result.render_failures,
            "speaker_intelligence": getattr(result, "speaker_intelligence", {}),
            "elapsed_s": round(time.time() - started, 1),
        }
    except (PipelineError, Exception) as exc:  # noqa: BLE001 - CLI boundary, must never crash the batch
        return {
            "source": source, "ok": False, "error": str(exc),
            "elapsed_s": round(time.time() - started, 1),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py", description="Headless batch runner for the clip engine.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="a single YouTube URL")
    source.add_argument("--upload", help="path to a single local video file")
    source.add_argument("--batch", help="text file: one YouTube URL or local file path per line")

    parser.add_argument("--api-key", default=os.getenv("GEMINI_API_KEY", ""), help="defaults to $GEMINI_API_KEY")
    parser.add_argument("--platform", default="tiktok", choices=list(PLATFORM_PROFILES))
    parser.add_argument("--max-clips", type=int, default=min(6, MAX_CLIPS_TO_GENERATE))
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--agentic-video", action="store_true", help="upload the complete source video, including audio, to Gemini for Agentic video understanding; use only when authorized")
    parser.add_argument("--speaker-intelligence", action="store_true", help="run optional local pyannote speaker diarization and diarization-guided face tracking; requires HF_TOKEN and the optional dependency set")
    parser.add_argument("--reframing", default="auto", choices=["auto", "center", "smooth_face", "dynamic_face", "hybrid"])
    parser.add_argument("--caption-preset", default="auto")
    parser.add_argument("--caption-theme", default=None)
    parser.add_argument("--caption-layout", default="auto")
    parser.add_argument("--caption-language", default="auto")
    parser.add_argument("--caption-debug", action="store_true", help="burn in word-timing diagnostics for caption troubleshooting")
    parser.add_argument("--no-captions", action="store_true", help="don't burn in captions")
    parser.add_argument("--source-has-burned-captions", action="store_true", help="avoid adding duplicate captions to uploaded video that already has visible text")
    parser.add_argument("--tighten-pacing", action="store_true", help="cut long internal dead-air pauses (opt-in)")
    parser.add_argument("--no-audio-event-analysis", action="store_true", help="skip the extra local RMS/peak event pass")
    parser.add_argument("--visual-motion-analysis", action="store_true", help="enable optional sparse optical-flow motion-event discovery (CPU cost; heuristic only)")
    parser.add_argument("--no-normalize-loudness", action="store_true", help="skip loudness normalization")
    parser.add_argument("--clean-audio", action="store_true", help="denoise + remove low-end rumble (opt-in)")
    parser.add_argument("--no-subtitles", action="store_true", help="skip SRT/VTT sidecar export")
    parser.add_argument("--no-thumbnail", action="store_true", help="skip cover-frame export")
    parser.add_argument("--no-analytics", action="store_true", help="don't append to the analytics ledger")
    parser.add_argument("--concurrency", type=int, default=RENDER_CONCURRENCY, help="parallel clip renders per video")
    parser.add_argument("--title", default="", help="video title override (only used with --upload)")
    parser.add_argument("--local-language", default="auto", help="transcription language hint (only used with --upload)")
    parser.add_argument(
        "--content-goal", default="balanced/automatic",
        choices=["balanced/automatic", "funny moments", "strong opinions/debate", "practical lessons", "surprising facts", "emotional/storytelling", "reactions/gameplay", "interview highlights"],
        help="optional editorial goal for candidate selection",
    )
    parser.add_argument("--creator-audience", default="", help="intended audience or subject")
    parser.add_argument("--preferred-language", default="auto", choices=["auto", "Arabic", "Egyptian Arabic", "English", "bilingual", "other"])
    parser.add_argument("--duration-min", type=int, default=20, help="preferred clip duration minimum in seconds")
    parser.add_argument("--duration-max", type=int, default=75, help="preferred clip duration maximum in seconds")
    parser.add_argument("--energy-tone", default="natural/balanced", help="e.g. calm, comedic, high-energy, cinematic")
    parser.add_argument("--audience-level", default="general/unspecified", choices=["general/unspecified", "general", "beginner", "intermediate", "expert"])
    parser.add_argument("--creator-style-guide", default="", help="optional brand vocabulary, CTA tone, and caption-style guidance")
    parser.add_argument("--profanity-policy", default="unspecified", choices=["unspecified", "avoid", "allowed"], help="policy for generated title/caption/CTA text; does not rewrite source transcript")
    parser.add_argument("--topics-include", default="", help="comma-separated preferred topics")
    parser.add_argument("--topics-avoid", default="", help="comma-separated topics to avoid")
    parser.add_argument("--creator-instruction", default="", help="free-text selection guidance, without fabricating source content")
    parser.add_argument("--quiet", action="store_true", help="suppress per-stage progress lines")
    parser.add_argument("--json-out", default=None, help="also write the run summary JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.api_key:
        parser.error("A Gemini API key is required: pass --api-key or set $GEMINI_API_KEY.")

    if args.batch:
        batch_path = Path(args.batch)
        if not batch_path.exists():
            parser.error(f"--batch file not found: {batch_path}")
        sources = _read_batch_file(batch_path)
        if not sources:
            parser.error(f"--batch file has no usable lines: {batch_path}")
    elif args.url:
        sources = [args.url]
    else:
        sources = [args.upload]

    configure_logging()
    options = _options_from_args(args)

    print(f"Processing {len(sources)} source(s) · platform={options.platform} · concurrency={options.concurrency}")
    run_results: list[dict[str, Any]] = []
    for i, source in enumerate(sources, start=1):
        print(f"\n[{i}/{len(sources)}] {source}")
        run_results.append(_process_one(source, args.api_key, options, quiet=args.quiet))

    ok_count = sum(1 for r in run_results if r["ok"])
    total_clips = sum(r.get("clip_count", 0) for r in run_results)
    print("\n" + "=" * 70)
    print(f"Done: {ok_count}/{len(run_results)} sources succeeded, {total_clips} clips rendered total.")
    for r in run_results:
        if r["ok"]:
            print(f"  ✓ {r['source']}: {r['clip_count']} clips ({r['elapsed_s']}s) — {r['title']}")
        else:
            print(f"  ✗ {r['source']}: {r['error']}")

    summary = {"sources_ok": ok_count, "sources_total": len(run_results), "total_clips": total_clips, "results": run_results}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"\nSummary written to {args.json_out}")

    return 0 if ok_count == len(run_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
