"""Optional strong object detector adapter.

Ultralytics is deliberately optional. The rest of the platform remains fully
functional without it and falls back to the lightweight perception pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class StrongDetection:
    category: str
    bbox: tuple[int, int, int, int]
    confidence: float
    source: str = "strong_detector"


class StrongDetectorUnavailable(RuntimeError):
    pass


class UltralyticsDetector:
    def __init__(self, model_name: str = "yolo11n.pt", confidence: float = 0.25, device: str | None = None):
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise StrongDetectorUnavailable("ultralytics is not installed. Install the optional [strong-detector] extra.") from exc
        self._model = YOLO(model_name)
        self.confidence = float(confidence)
        self.device = device

    def detect(self, frame: np.ndarray) -> list[StrongDetection]:
        kwargs: dict[str, Any] = {"conf": self.confidence, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        results = self._model.predict(frame, **kwargs)
        output: list[StrongDetection] = []
        for result in results:
            names = getattr(result, "names", {})
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                cls = int(box.cls[0].item())
                x1, y1, x2, y2 = map(int, xyxy)
                output.append(StrongDetection(str(names.get(cls, cls)), (x1, y1, max(1, x2-x1), max(1, y2-y1)), conf))
        return output
