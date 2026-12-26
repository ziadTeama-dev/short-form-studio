# Editorial benchmark (private annotations, no source media committed)

This benchmark measures whether candidates overlap human-marked highlights and
how much correction/rejection they require. It is a regression harness, not a
statistically definitive comparison with other products.

## Files

- `annotation.schema.json`: source-level JSON Schema.
- `annotations.template.jsonl`: one example record to copy and replace; it is
  illustrative only and is **not** a real annotation.
- `predictions.template.jsonl`: one illustrative candidate/review record.

Each JSONL file has one source record per line. Annotate authorized/licensed or
consented material only. Keep actual videos, full transcripts, creator names,
personal data, and sensitive media outside version control. Use a stable
pseudonymous `reviewer_key`. `source_reference` should be a non-sensitive path
or authorized URL, and `source_hash` should identify the exact source version.

The annotations file supports `source_id`, `source_hash`, `source_reference`,
`languages`, `genre`, `reviewer_key`, and timecoded `highlights`. Each highlight
is marked `keep` or `reject`, with optional independent-understandability,
setup/payoff availability, reason, important events, and transcript/caption
error notes. The predictions file contains ranked candidate intervals. Human
review fields are optional; unknown labels must be omitted or set to `null`,
not converted to `false` or zero.

After each review session, create/enrich a prediction record for each source:
set `human_decision` to `keep` or `reject` only after a human decision; record
`story_failure`, `redundant`, `framing_failure`, and `technical_qc_failure`
only when actually reviewed; count caption corrections and correction minutes
when measured. At source level, record time to first usable export, provider
calls/latency, and cost only when known. Missing cost stays null.

Run from the repository root:

```bash
python evaluate_editorial.py \
  --annotations private/editorial-annotations.jsonl \
  --predictions private/editorial-predictions.jsonl \
  --top-k 5 \
  --iou-threshold 0.5 \
  --out reports/editorial-benchmark.json
```

The report includes source counts, overall metrics, language and genre slices,
metric definitions, sample counts/denominators, highlight recall@K, interval IoU
and boundary error, human keep rate, story/context failures, duplication,
framing/QC failures, caption correction burden, time to first usable export,
and only the provider usage/cost information that was actually supplied. Metrics
with no labeled denominator are null. Inspect small sample sizes and reviewer
agreement before drawing product conclusions.
