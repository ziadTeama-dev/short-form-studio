import tempfile
import threading
import unittest
from pathlib import Path

from modules.analytics import (
    append_clip_record,
    default_ledger_path,
    read_records,
    summarize,
)


class TestLedgerBasics(unittest.TestCase):
    def test_default_ledger_path(self):
        p = default_ledger_path("/tmp/output")
        self.assertEqual(p, Path("/tmp/output/analytics_log.jsonl"))

    def test_append_and_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "log.jsonl"
            append_clip_record(ledger, {"virality_score": 80, "platform": "tiktok"})
            append_clip_record(ledger, {"virality_score": 60, "platform": "instagram"})
            records = read_records(ledger)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["virality_score"], 80)
            self.assertIn("logged_at", records[0])

    def test_read_missing_file_returns_empty(self):
        self.assertEqual(read_records("/tmp/does-not-exist-xyz/log.jsonl"), [])

    def test_read_skips_corrupted_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "log.jsonl"
            ledger.write_text('{"virality_score": 1}\nnot json\n{"virality_score": 2}\n')
            records = read_records(ledger)
            self.assertEqual(len(records), 2)

    def test_concurrent_appends_do_not_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "log.jsonl"

            def write_many(start):
                for i in range(20):
                    append_clip_record(ledger, {"virality_score": start + i})

            threads = [threading.Thread(target=write_many, args=(i * 100,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            records = read_records(ledger)
            self.assertEqual(len(records), 80)


class TestSummarize(unittest.TestCase):
    def test_empty_records(self):
        self.assertEqual(summarize([]), {"clip_count": 0})

    def test_aggregates_by_content_type_and_platform(self):
        records = [
            {"virality_score": 90, "content_type": "podcast", "platform": "tiktok", "reframing_strategy": "smooth_face"},
            {"virality_score": 70, "content_type": "podcast", "platform": "tiktok", "reframing_strategy": "smooth_face"},
            {"virality_score": 50, "content_type": "gaming", "platform": "instagram", "reframing_strategy": "center"},
        ]
        summary = summarize(records)
        self.assertEqual(summary["clip_count"], 3)
        self.assertEqual(summary["avg_virality_score"], 70.0)
        podcast_row = next(r for r in summary["by_content_type"] if r["key"] == "podcast")
        self.assertEqual(podcast_row["avg_score"], 80.0)
        self.assertEqual(podcast_row["count"], 2)
        # Highest-avg-score group should be sorted first.
        self.assertEqual(summary["by_content_type"][0]["key"], "podcast")

    def test_records_missing_score_are_ignored_in_averages(self):
        records = [{"content_type": "podcast"}, {"virality_score": 80, "content_type": "podcast"}]
        summary = summarize(records)
        self.assertEqual(summary["avg_virality_score"], 80.0)


if __name__ == "__main__":
    unittest.main()
