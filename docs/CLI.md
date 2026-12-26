# CLI / batch automation

`cli.py` runs the same pipeline as the Streamlit app (`modules/pipeline.py`)
without a browser, so it can run unattended: a cron job, a worker process, a
CI pipeline, or just a terminal you don't want to babysit.

## Install

Same dependencies as the app — `pip install -r requirements.txt`. No extra
packages are needed for the CLI itself.

## Single video

```bash
python cli.py --url https://www.youtube.com/watch?v=XXXXXXXXXXX \
  --api-key "$GEMINI_API_KEY" \
  --platform tiktok \
  --max-clips 5
```

## A local file instead of YouTube

```bash
python cli.py --upload ./podcast_episode.mp4 \
  --api-key "$GEMINI_API_KEY" \
  --title "Episode 42: Guest Name" \
  --local-language en \
  --content-goal "funny moments" \
  --preferred-language "Egyptian Arabic" \
  --topics-avoid "introductions,sponsor reads" \
  --creator-instruction "Preserve the setup and the punchline"
```

## Batch: many sources in one run

Put one YouTube URL or local file path per line in a text file (blank lines
and `#` comments are ignored):

```text
# sources.txt
https://www.youtube.com/watch?v=aaaaaaaaaaa
https://www.youtube.com/watch?v=bbbbbbbbbbb
./local_backup/older_episode.mp4
```

```bash
python cli.py --batch sources.txt \
  --api-key "$GEMINI_API_KEY" \
  --platform youtube_shorts \
  --concurrency 3 \
  --json-out run_summary.json
```

Each source is processed independently — one failing video (bad URL, video
too long, no usable transcript) doesn't stop the rest of the batch. The exit
code is `0` only if *every* source produced at least one clip; `1` if any
source failed outright. `--json-out` writes a machine-readable summary
(`sources_ok`, `total_clips`, per-source results including clip paths and any
render failures) for scripting around.

## Useful flags

| Flag | Default | What it does |
|---|---|---|
| `--platform` | `tiktok` | `tiktok`, `instagram`, or `youtube_shorts` |
| `--max-clips` | 6 | Cap on clips generated per video |
| `--reframing` | `auto` | `auto`, `center`, `smooth_face`, `dynamic_face`, `hybrid` |
| `--caption-preset` | `auto` | `auto` lets Gemini choose per clip |
| `--no-captions` | off | Skip burned-in captions entirely |
| `--caption-debug` | off | Burn timing diagnostics into captions for troubleshooting |
| `--source-has-burned-captions` | off | Avoid duplicating already burned-in captions (mainly for uploads) |
| `--tighten-pacing` | off | Cut long internal dead-air pauses (see main README for the trade-offs) |
| `--no-normalize-loudness` | off | Skip loudness normalization (on by default) |
| `--clean-audio` | off | Denoise + remove low-end rumble (best for noisy room/mic audio) |
| `--no-subtitles` | off | Skip SRT/VTT sidecar export (on by default) |
| `--no-thumbnail` | off | Skip auto cover-frame export (on by default) |
| `--concurrency` | 2 | Parallel clip renders *per video* |
| `--content-goal` | `balanced/automatic` | Ranking intent: funny moments, strong opinions/debate, practical lessons, surprising facts, emotional/storytelling, reactions/gameplay, or interview highlights |
| `--creator-audience` | empty | Target audience or subject description |
| `--preferred-language` | `auto` | `Arabic`, `Egyptian Arabic`, `English`, `bilingual`, or `other`; this guides rather than translates the source |
| `--duration-min` / `--duration-max` | 20 / 75 | Preferred duration range; complete setup/payoff remains more important than duration preference |
| `--energy-tone` | `natural/balanced` | Tone/energy preference |
| `--topics-include` / `--topics-avoid` | empty | Comma-separated topics used as ranking guidance |
| `--creator-instruction` | empty | Free-text editorial preference; cannot justify fabricated dialogue or incomplete stories |
| `--quiet` | off | Suppress the per-stage progress lines |

Run `python cli.py --help` for the full list.

The optional creator brief is passed into the same pipeline as the Streamlit
controls. Every brief field, the transcript, title, platform/model, shot map,
and frame sampling settings affect the analysis cache key, so a changed brief
does not silently reuse a prior selection. Candidate-specific frames are
sampled for up to six shortlisted candidates (12 images by default) and include
candidate IDs and exact source timestamps in the critic prompt. Tune the bounds
with `AI_CANDIDATE_FRAME_CANDIDATES`, `AI_CANDIDATE_FRAMES_PER_WINDOW`, and
`AI_CANDIDATE_FRAME_MAX` (hard-capped to avoid unbounded image uploads).

## What it does **not** do (yet)

- One CLI invocation targets a single platform. Exporting the same picked
  clips to multiple platforms in one pass (without re-downloading/
  re-analyzing the source) is a natural next step but isn't implemented —
  today, run the CLI once per platform.
- There's no built-in scheduler; pair `--batch` with your own cron/systemd
  timer/CI schedule.
