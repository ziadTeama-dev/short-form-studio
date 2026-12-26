# Caption Engine

A production-grade, word-by-word caption system for the vertical clip
renderer, built to look like professionally edited TikTok / Reels / Shorts
captions instead of generic burned-in subtitles.

It renders through the **same FFmpeg `subtitles` filter** the app already
used (ASS/libass) — no new runtime dependency, no new rendering backend.
Every visual effect (word highlighting, the pop-in animation, glow, RTL
text) is expressed as standard ASS override tags, so it works anywhere the
existing pipeline already runs.

```
modules/captions/
├── config.py            CaptionConfig, THEMES, PRESETS, legacy style mapping
├── word_timestamps.py    WordTimestampProcessor — transcript -> clean Word objects
├── segmenter.py           CaptionSegmenter -> CaptionCard groups
├── emphasis.py            EmphasisDetector — numbers/ALLCAPS/power words/...
├── layout_engine.py       CaptionLayoutEngine — line wrapping + safe-zone position
├── style_engine.py        CaptionStyleEngine — CaptionConfig -> ASS style/override codes
├── animator.py            pop-in animation as an ASS \t transform
├── renderer.py            CaptionRenderer — assembles ASS Dialogue events
└── engine.py               CaptionEngine facade / build_caption_ass() convenience fn
```

## Quick start

```python
from modules.captions import build_caption_ass

result = build_caption_ass(
    transcript,      # list of cue dicts, same shape the app already produces
    clip_start=12.0,
    clip_end=28.4,
    preset="viral",  # or theme=/layout=/style= — see below
)
print(result.ass_text)   # full .ass document, ready to write to disk
print(result.word_count, result.estimated_word_count)  # how many words used real vs. estimated timing
```

`process_clip(...)` in `modules/video_processor.py` calls this internally —
you normally don't need to call the caption engine directly unless you're
scripting/testing it in isolation.

## Using it from `process_clip`

```python
process_clip(
    input_path, output_path, start, end,
    transcript=transcript,
    add_captions=True,
    caption_style="viral",        # preset name, theme name, or legacy name — see below
    caption_theme="VIRAL_RED",    # optional: override the preset's color palette
    caption_layout="single_word", # optional: override the preset's layout
    caption_language="es",        # optional: defaults to "en"
    caption_debug=False,          # optional: word-timing overlay for diagnosing sync issues
    caption_overrides={"font_size": 90, "emphasis_enabled": False},  # optional: any CaptionConfig field
)
```

`caption_style` accepts three kinds of value, resolved by `resolve_style_name`:

| You pass            | Resolves to                                               |
|---------------------|-------------------------------------------------------------|
| `"bold"`, `"highlight"`, `"minimal"`, `"elegant"` | the old four caption styles, mapped onto an equivalent new preset (see table below) — **existing callers keep working unmodified** |
| `"viral"`, `"clean"`, `"podcast"`, `"cinematic"`, `"high_energy"` | that preset directly |
| `"viral_yellow"`, `"neon"`, ... (any theme name, case-insensitive) | the default preset with that color theme |
| anything unrecognized | falls back to the `"viral"` preset rather than raising |

Legacy mapping:

| old `caption_style` | new preset      | new theme     | new layout          |
|----------------------|-----------------|---------------|----------------------|
| `"bold"`             | `viral`         | VIRAL_YELLOW  | highlight_phrase     |
| `"highlight"`        | `high_energy`   | VIRAL_YELLOW  | highlight_phrase     |
| `"minimal"`          | `clean`         | CLEAN_WHITE   | rolling_words        |
| `"elegant"`          | `cinematic`     | MINIMAL       | single_word          |

## Presets

| Preset       | Layout               | Feel                                             |
|--------------|-----------------------|----------------------------------------------------|
| `viral`      | highlight_phrase      | Bold yellow highlight on the spoken word, punchy pop. The default "TikTok" look. |
| `clean`      | rolling_words          | Minimal white text, small rolling window, no color highlight — just a subtle pop. |
| `podcast`    | highlight_phrase      | Larger, calmer, very readable; still highlights the active word. |
| `cinematic`  | single_word            | One word at a time, dead-center, elegant/subtle — the "lower-third" feel upgraded. |
| `high_energy`| centered_word_pop     | Big, aggressive, sentence builds up word-by-word with a strong overshoot pop. |

## Themes (color palettes)

`VIRAL_YELLOW` (default), `VIRAL_RED`, `VIRAL_BLUE`, `CLEAN_WHITE`, `NEON`,
`MINIMAL`, `HORMOZI_INSPIRED` — see `modules/captions/config.py::THEMES` for
exact colors. A theme only touches color/stroke/glow fields; it doesn't
change typography size, layout, or timing.

## Layout styles

* **`highlight_phrase`** — the full caption card stays on screen; only the
  word currently being spoken gets the active color + pop. (Style D /
  "Emphasis" / classic Hormozi-style highlight captions.)
* **`rolling_words`** — same idea as `highlight_phrase` but *without* the
  color change — words simply pop in as they're spoken. (Style B.)
* **`single_word`** — only the current word is on screen at all, large and
  centered. (Style C.)
* **`centered_word_pop`** — the sentence progressively builds up on screen,
  word by word, as it's spoken; the newest word pops in highlighted. (Style A.)

Emphasis-flagged words (numbers, `$` amounts, ALL-CAPS, power/emotion
words — see `emphasis.py`) get a persistent accent color + slightly larger
scale *whenever visible*, independent of which word is currently active.
When a word is both emphasis-flagged and the active word, the active state
takes visual precedence.

## Configuration

Every visual/behavioral knob lives on `CaptionConfig`
(`modules/captions/config.py`) — nothing is hard-coded in the renderer.
Build one directly for full control:

```python
from modules.captions import CaptionConfig, CaptionEngine

config = CaptionConfig(
    font_family="Poppins", font_size=80, font_weight=800,
    max_words_per_line=4, max_lines=2,
    text_color="#FFFFFF", active_word_color="#FFD400",
    stroke_width=6, shadow=True, glow=False,
    active_word_scale=1.15, pop_animation=True,
    layout="highlight_phrase", position="bottom_center",
    emphasis_enabled=True, language="en",
)
result = CaptionEngine(config).build(transcript, clip_start, clip_end, platform_margin_v=660)
```

Or layer overrides onto a preset/theme with `build_config(...)` (this is
what `build_caption_ass` and `process_clip` do under the hood):

```python
from modules.captions import build_config
config = build_config(preset="viral", theme="NEON", font_size=90, emphasis_enabled=False)
```

See the `CaptionConfig` dataclass for the full field list (typography,
segmentation, colors, stroke/shadow/glow, pop-animation timing, position/
safe-margins, emphasis toggles, language).

## Multi-language / RTL

Set `language="ar"` (or `he`/`fa`/`ur`) and the engine:
* switches to a script-appropriate default font (`Amiri` for Arabic/Farsi,
  `Noto Sans Hebrew` for Hebrew, `Noto Nastaliq Urdu` for Urdu) unless you
  pass an explicit `font_family`, with graceful fontconfig fallback if that
  exact font isn't installed;
* relies on libass + fribidi/harfbuzz (already linked into the project's
  FFmpeg build) for correct bidi reordering and glyph shaping — words are
  joined in normal logical reading order, the renderer never manually
  reverses text;
* keeps center alignment throughout, which is direction-agnostic.

Non-English languages other than the curated RTL set use the same pipeline;
only the (English-only) power/emotion word lists in `EmphasisDetector` are
skipped — numeric, currency, and ALL-CAPS emphasis signals still work in
any language.

## Debug mode

Pass `debug=True` (or `caption_debug=True` to `process_clip`) to overlay
each word's text, timestamps, and active/emphasis flags in a small
monospace strip at the top of frame — useful for diagnosing sync issues
without needing to read the raw `.ass` file.

## Edge cases handled

Empty/`None` transcript, malformed cue entries (missing/non-numeric
start/duration), missing or partial word-level timestamps (falls back to
an even-split estimate — `CaptionBuildResult.estimated_word_count` tells
you how many words used the fallback), overlapping/identical word
timestamps (repaired to strictly monotonic), extremely long words, very
fast or very slow speech, and non-Latin scripts — none of these raise; see
`tests/test_caption_engine.py` for the full coverage matrix.

## Testing

```bash
python -m pytest tests/test_caption_engine.py -v
```

Covers word-timestamp processing, active-word detection, segmentation,
line wrapping, safe-zone positioning, emphasis detection, animation
timing, missing timestamps, RTL languages, long captions, very fast/slow
speech, and one end-to-end test that renders real captions onto a
synthetic video through the actual FFmpeg `subtitles` filter.
