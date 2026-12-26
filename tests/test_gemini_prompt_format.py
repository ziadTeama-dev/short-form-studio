
from pathlib import Path

from modules.gemini_analyzer import _weighted_score


def test_literal_retention_curve_json_example_is_not_python_format_specifier():
    source = Path("modules/gemini_analyzer.py").read_text(encoding="utf-8")
    assert 'such as {{"t": 0.0, "r": 0.96}}' in source
    # Also ensure the weighted scorer remains importable after parsing the module.
    assert _weighted_score(80, 80, 80, 80, 80, 80, 80) > 0
    assert "caption_reason" in source
    assert "Never invent facts" in source
