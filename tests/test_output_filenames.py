from modules.utils import make_output_filename


def test_same_source_and_index_get_unique_names_across_jobs():
    one = make_output_filename(1, "abc123", "tiktok", job_id="job-a-123456")
    two = make_output_filename(1, "abc123", "tiktok", job_id="job-b-987654")
    assert one != two
    assert one.endswith(".mp4")
    assert "job-a-1234" in one


def test_legacy_filename_calls_remain_compatible():
    assert make_output_filename(1, "abc123", "tiktok") == "clip_01_tiktok_abc123.mp4"
