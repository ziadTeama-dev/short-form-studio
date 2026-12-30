from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from modules.timeline_component import accept_component_ranges

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_component_change_is_accepted_only_for_current_revision():
    current = [{"start": 0.0, "end": 5.0}, {"start": 10.0, "end": 16.0}]
    payload = {
        "revision": 7,
        "action": "trim",
        "ranges": [{"start": 0.5, "end": 5.0}, {"start": 10.0, "end": 16.0}],
    }
    accepted = accept_component_ranges(
        payload, current_revision=7, current_ranges=current, clip_start=0, clip_end=16,
    )
    assert accepted == [{"start": 0.5, "end": 5.0}, {"start": 10.0, "end": 16.0}]
    assert accept_component_ranges(
        payload, current_revision=8, current_ranges=current, clip_start=0, clip_end=16,
    ) is None


def test_component_payload_rejects_overlaps_out_of_bounds_and_noops():
    current = [{"start": 0.0, "end": 5.0}, {"start": 10.0, "end": 16.0}]
    kwargs = {"current_revision": 2, "current_ranges": current, "clip_start": 0, "clip_end": 16}
    overlapping = {"revision": 2, "ranges": [{"start": 0, "end": 11}, {"start": 10, "end": 16}]}
    outside = {"revision": 2, "ranges": [{"start": -1, "end": 5}, {"start": 10, "end": 16}]}
    same = {"revision": 2, "ranges": current}
    assert accept_component_ranges(overlapping, **kwargs) is None
    assert accept_component_ranges(outside, **kwargs) is None
    assert accept_component_ranges(same, **kwargs) is None
    assert accept_component_ranges(None, **kwargs) is None


def test_component_reordering_is_preserved_as_output_order():
    current = [{"start": 0, "end": 4}, {"start": 8, "end": 12}, {"start": 14, "end": 18}]
    payload = {"revision": 0, "action": "reorder", "ranges": [current[2], current[0], current[1]]}
    accepted = accept_component_ranges(
        payload, current_revision=0, current_ranges=current, clip_start=0, clip_end=18,
    )
    assert accepted == [current[2], current[0], current[1]]


def test_component_frontend_is_local_and_javascript_parses():
    root = PROJECT_ROOT / "components" / "multitrack_timeline"
    html = (root / "index.html").read_text(encoding="utf-8")
    javascript = root / "timeline_editor.js"
    assert 'src="./timeline_logic.js"' in html
    assert 'src="./timeline_editor.js"' in html
    assert "streamlit:componentReady" in javascript.read_text(encoding="utf-8")
    assert "streamlit:setComponentValue" in javascript.read_text(encoding="utf-8")
    node = shutil.which("node")
    if node:
        result = subprocess.run([node, "--check", str(javascript)], text=True, capture_output=True, timeout=10)
        assert result.returncode == 0, result.stderr


def test_browser_timeline_logic_trims_without_overlap_and_reorders():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the browser timeline JavaScript checks.")
    logic_path = PROJECT_ROOT / "components" / "multitrack_timeline" / "timeline_logic.js"
    script = r'''
const assert = require("node:assert/strict");
const logic = require(process.argv[1]);
const original = [{start:0,end:5},{start:8,end:12},{start:15,end:19}];
const edge = logic.trimRange(original,0,"end",10,0,20);
assert.deepEqual(edge, [{start:0,end:8},{start:8,end:12},{start:15,end:19}]);
const moved = logic.trimRange(original,1,"move",10,0,20);
assert.deepEqual(moved, [{start:0,end:5},{start:11,end:15},{start:15,end:19}]);
const reordered = logic.reorderRanges(original,0,2);
assert.deepEqual(reordered, [original[1],original[2],original[0]]);
assert.equal(logic.equalRanges(original,logic.copyRanges(original)), true);
'''
    result = subprocess.run([node, "-e", script, str(logic_path)], text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_component_drag_smoke_emits_streamlit_values():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the browser timeline JavaScript checks.")
    harness = PROJECT_ROOT / "tests" / "fixtures" / "multitrack_component_harness.cjs"
    component_dir = PROJECT_ROOT / "components" / "multitrack_timeline"
    result = subprocess.run(
        [node, str(harness), str(component_dir)],
        text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "trim, reorder, playback playhead mapping and source/output click-to-seek" in result.stdout


def test_preview_time_mapping_handles_reordered_source_ranges():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the browser timeline JavaScript checks.")
    logic_path = PROJECT_ROOT / "components" / "multitrack_timeline" / "timeline_logic.js"
    script = r'''
const assert = require("node:assert/strict");
const logic = require(process.argv[1]);
const ranges = [{start:12,end:15},{start:2,end:6}];
assert.deepEqual(logic.mapOutputTimeToSource(ranges, 1), {
  sourceTime:13, outputTime:1, pieceIndex:0, pieceOutputStart:0, pieceOutputEnd:3
});
assert.deepEqual(logic.mapOutputTimeToSource(ranges, 3), {
  sourceTime:2, outputTime:3, pieceIndex:1, pieceOutputStart:3, pieceOutputEnd:7
});
assert.deepEqual(logic.mapSourceTimeToOutput(ranges, 3), {
  sourceTime:3, outputTime:4, pieceIndex:1, pieceOutputStart:3, pieceOutputEnd:7
});
assert.equal(logic.mapSourceTimeToOutput(ranges, 8), null);
const adjacentButReordered = [{start:5,end:8},{start:0,end:5}];
assert.equal(logic.mapSourceTimeToOutput(adjacentButReordered, 5).pieceIndex, 0);
assert.equal(logic.mapOutputTimeToSource([], 1), null);

'''
    result = subprocess.run([node, "-e", script, str(logic_path)], text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
