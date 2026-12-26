from modules.video_processor import _render_rate_controls

def test_render_rate_controls_are_size_safe():
    assert _render_rate_controls(20.0) == ("6M", "12M")
    assert _render_rate_controls(45.0) == ("7M", "14M")
    assert _render_rate_controls(75.0) == ("8M", "16M")
