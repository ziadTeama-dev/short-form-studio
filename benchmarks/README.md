# Reframing Benchmark Dataset

Place externally supplied benchmark videos in the category folders. Videos are intentionally not bundled.

Each sample can optionally have a JSON annotation file with the same basename, for example:

```json
[
  {"start": 12.4, "end": 16.8, "focus": "face"},
  {"timestamp": 24.1, "preferred_crop": {"x": 0.62, "y": 0.51, "scale": 0.78}}
]
```

For a more detailed schema, `start`, `end`, `focus`, and `preferred_crop` are supported. Sparse keyframes are preferred to labeling every frame.

Run:

```bash
python benchmark.py --dataset benchmarks/
```

The benchmark produces JSON under `reports/` and optional debug camera-path reports. It does not claim human/editor quality unless ground-truth annotations are supplied.
