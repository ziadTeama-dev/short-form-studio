from pathlib import Path
from unittest.mock import patch

from modules.quality_control import _evaluate_visual_samples, _audio_warnings


def test_near_black_run_emits_soft_warning_only():
    samples = [
        (0.0, 80.0, 25.0, None),
        (1.0, 1.0, 0.5, 0.0),
        (2.0, 1.2, 0.4, 0.1),
        (3.0, 90.0, 30.0, 12.0),
    ]
    warnings = _evaluate_visual_samples(samples)
    assert any("Near-black/blank" in warning for warning in warnings)


def test_long_near_identical_run_emits_low_confidence_warning():
    samples = [(float(i), 90.0, 20.0, None if i == 0 else 0.05) for i in range(7)]
    warnings = _evaluate_visual_samples(samples)
    assert any("low-confidence" in warning for warning in warnings)


def test_audio_warning_parser_detects_silence_and_near_clipping(tmp_path: Path):
    process = type("Result", (), {
        "returncode": 0,
        "stderr": "silence_start: 0\nsilence_end: 2.5 | silence_duration: 2.5\nmax_volume: 0.0 dB",
        "stdout": "",
    })()
    with patch("modules.quality_control.find_ffmpeg", return_value="ffmpeg"), \
         patch("modules.quality_control.run_command", return_value=process):
        warnings = _audio_warnings(tmp_path / "clip.mp4", 10.0)
    assert any("silence" in warning.lower() for warning in warnings)
    assert any("0 dBFS" in warning for warning in warnings)


def test_advisory_scan_keeps_uncertain_findings_in_human_review(tmp_path):
    from modules.quality_control import inspect_post_render_quality

    with patch("modules.quality_control._sample_visual_signals", return_value=[]), \
         patch("modules.quality_control._audio_warnings", return_value=["Check an audio pause."]), \
         patch("modules.quality_control.find_ffmpeg", return_value="ffmpeg"):
        qc = inspect_post_render_quality(tmp_path / "not-a-real-video.mp4", 12.0)

    assert qc["hard_failures"] == []
    assert qc["repair_suggestions"] == []
    assert qc["human_review_warnings"] == ["Check an audio pause."]
    assert qc["checks"]["technical_media_validation"] == "not_checked_by_advisory_scan"


def test_strict_media_validation_marks_technical_check_as_passed_after_success(tmp_path):
    from modules.quality_control import validate_rendered_clip

    metadata = {"duration": 12.0, "width": 1080, "height": 1920, "codec": "h264"}
    with patch("modules.quality_control.validate_media_file", return_value=metadata), \
         patch("modules.quality_control.probe_media"), \
         patch("modules.quality_control.inspect_post_render_quality", return_value={
             "status": "passed_or_no_signal", "warnings": [], "checks": {
                 "technical_media_validation": "not_checked_by_advisory_scan"
             }
         }):
        result = validate_rendered_clip(
            tmp_path / "mock.mp4", min_duration=8.0, max_duration=90.0,
            expected_width=1080, expected_height=1920,
        )
    assert result["qc"]["checks"]["technical_media_validation"] == "passed"
