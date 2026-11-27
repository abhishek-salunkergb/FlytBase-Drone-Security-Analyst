"""Independent object detection abstractions and OpenCV synthetic detector."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class VisualDetection:
    """Normalized 2D bounding-box detection produced by a vision detector."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class ObjectDetector(ABC):
    """Abstract base class for pluggable frame detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[VisualDetection]:
        """Detect objects inside a BGR OpenCV image array."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _HSVBand:
    class_id: int
    class_name: str
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


class ColorShapeDetector(ObjectDetector):
    """Deterministic OpenCV HSV-band + morphological contour detector for synthetic patrol footage.

    Designed for reproducible offline testing on synthetic patrol videos without
    requiring external neural-network weights. Not intended for uncalibrated
    real-world aerial footage (use a VLM or UltralyticsDetector for real imagery).
    """

    def __init__(self, min_area: int = 240) -> None:
        self.min_area = min_area
        self._bands: tuple[_HSVBand, ...] = (
            # Crimson/red marker -> person
            _HSVBand(0, "person", (0, 140, 120), (10, 255, 255)),
            # Amber/yellow marker -> forklift
            _HSVBand(1, "forklift", (18, 130, 130), (35, 255, 255)),
            # Cobalt/blue marker -> truck / car
            _HSVBand(2, "truck", (100, 130, 100), (130, 255, 255)),
        )
        self._kernel = np.ones((3, 3), dtype=np.uint8)

    def detect(self, frame: np.ndarray) -> list[VisualDetection]:
        if frame is None or frame.size == 0:
            return []
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detections: list[VisualDetection] = []
        for band in self._bands:
            mask = cv2.inRange(hsv, np.array(band.lower), np.array(band.upper))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                # Confidence reflects fill ratio inside bounding rect (clamped to [0.5, 0.99])
                fill_ratio = min(0.99, max(0.5, area / max(float(w * h), 1.0)))
                detections.append(
                    VisualDetection(
                        bbox=(float(x), float(y), float(x + w), float(y + h)),
                        confidence=round(fill_ratio, 3),
                        class_id=band.class_id,
                        class_name=band.class_name,
                    )
                )
        return detections


class UltralyticsDetector(ObjectDetector):
    """Optional Ultralytics YOLO wrapper (requires optional `cv` dependencies)."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.35,
        device: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "UltralyticsDetector requires optional `cv` packages (`pip install -e .[cv]`)."
            ) from exc
        self._model = YOLO(model_path)
        self.confidence = confidence
        self.device = device

    def detect(self, frame: np.ndarray) -> list[VisualDetection]:
        results = self._model.predict(
            frame, conf=self.confidence, device=self.device, verbose=False
        )
        if not results or results[0].boxes is None:
            return []
        res = results[0]
        names = res.names
        out: list[VisualDetection] = []
        for xyxy, conf, cls in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
            strict=False,
        ):
            cid = int(cls)
            out.append(
                VisualDetection(
                    bbox=tuple(float(v) for v in xyxy),  # type: ignore[arg-type]
                    confidence=float(conf),
                    class_id=cid,
                    class_name=str(names[cid]).lower(),
                )
            )
        return out
