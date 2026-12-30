"""Regression tests for invalid non-finite clip boundaries."""
import math
from types import SimpleNamespace

import pytest

from modules.pipeline import PipelineError, PipelineOptions, PreparedJob, render_prepared


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (math.nan, 20.0),
        (10.0, math.nan),
        (math.inf, 20.0),
        (10.0, math.inf),
        (-math.inf, 20.0),
        (10.0, -math.inf),
    ],
)
def test_render_prepared_rejects_non_finite_candidate_boundaries(tmp_path, start, end):
    prepared = PreparedJob(
        job_id="non-finite-boundaries",
        workspace=tmp_path,
        actual_video_path=tmp_path / "source.mp4",
        transcript=[],
        caption_transcript=[],
        info={"title": "Boundary validation fixture"},
        source_id="synthetic",
        duration=120.0,
        options=PipelineOptions(),
        shot_boundaries=[0.0, 120.0],
        segments=[SimpleNamespace(start_time=start, end_time=end)],
    )

    with pytest.raises(PipelineError, match="invalid boundaries"):
        render_prepared(prepared)

    # Validation errors must leave the prepared draft reusable for correction.
    assert prepared._consumed is False
