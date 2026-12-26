from pathlib import Path
from unittest.mock import patch

from modules.gemini_analyzer import _analysis_cache_path, ANALYSIS_CACHE_VERSION


def test_cache_path_changes_with_prompt_or_schema_fingerprint(tmp_path: Path):
    with patch("modules.gemini_analyzer._analysis_cache_fingerprint", return_value="prompt-v1-schema-a"):
        before = _analysis_cache_path(tmp_path, "video_gemini_model_tiktok")
    with patch("modules.gemini_analyzer._analysis_cache_fingerprint", return_value="prompt-v2-schema-b"):
        after = _analysis_cache_path(tmp_path, "video_gemini_model_tiktok")
    assert before != after
    assert ANALYSIS_CACHE_VERSION in before.name
    assert "prompt-v1-schema-a" in before.name
    assert "prompt-v2-schema-b" in after.name
