"""Independent multi-object tracker combining bounding-box IoU and centroid distance."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import hypot

from drone_analyst.vision.detector import VisualDetection


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0.0 else 0.0


@dataclass(slots=True)
class TrackedObject:
    """Active object track with persistent ID and motion trail."""

    track_id: int
    detection: VisualDetection
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    age_frames: int = 1

    @property
    def center(self) -> tuple[float, float]:
        return self.detection.center


class MultiObjectTracker(ABC):
    """Abstract base class for frame-to-frame object trackers."""

    @abstractmethod
    def update(self, detections: list[VisualDetection]) -> list[TrackedObject]:
        """Associate current frame detections with active tracks."""
        raise NotImplementedError


@dataclass(slots=True)
class _TrackSlot:
    track_id: int
    detection: VisualDetection
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    age_frames: int = 1
    missed_frames: int = 0


class IoUCentroidTracker(MultiObjectTracker):
    """Matches same-class detections using combined IoU overlap and normalized centroid distance."""

    def __init__(
        self,
        max_center_distance: float = 100.0,
        min_iou_fallback: float = 0.15,
        max_missed_frames: int = 10,
        max_trajectory_len: int = 50,
    ) -> None:
        self.max_center_distance = max_center_distance
        self.min_iou_fallback = min_iou_fallback
        self.max_missed_frames = max_missed_frames
        self.max_trajectory_len = max_trajectory_len
        self._next_id = 1
        self._slots: dict[int, _TrackSlot] = {}

    def update(self, detections: list[VisualDetection]) -> list[TrackedObject]:
        # Build scored association candidates: higher score is better
        scored_pairs: list[tuple[float, int, int]] = []
        for tid, slot in self._slots.items():
            sx, sy = slot.detection.center
            for idx, det in enumerate(detections):
                if det.class_name != slot.detection.class_name:
                    continue
                iou = compute_iou(slot.detection.bbox, det.bbox)
                dist = hypot(det.center[0] - sx, det.center[1] - sy)
                if iou < self.min_iou_fallback and dist > self.max_center_distance:
                    continue
                dist_score = max(0.0, 1.0 - (dist / max(self.max_center_distance, 1.0)))
                score = (0.6 * iou) + (0.4 * dist_score)
                scored_pairs.append((score, tid, idx))

        scored_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        assignments: dict[int, int] = {}

        for _, tid, idx in scored_pairs:
            if tid in matched_tracks or idx in matched_dets:
                continue
            assignments[tid] = idx
            matched_tracks.add(tid)
            matched_dets.add(idx)

        for tid in list(self._slots):
            slot = self._slots[tid]
            det_idx = assignments.get(tid)
            if det_idx is None:
                slot.missed_frames += 1
                if slot.missed_frames > self.max_missed_frames:
                    del self._slots[tid]
                continue
            det = detections[det_idx]
            slot.detection = det
            slot.missed_frames = 0
            slot.age_frames += 1
            slot.trajectory.append(det.center)
            if len(slot.trajectory) > self.max_trajectory_len:
                slot.trajectory = slot.trajectory[-self.max_trajectory_len :]

        for idx, det in enumerate(detections):
            if idx in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._slots[tid] = _TrackSlot(
                track_id=tid,
                detection=det,
                trajectory=[det.center],
            )

        return [
            TrackedObject(
                track_id=slot.track_id,
                detection=slot.detection,
                trajectory=list(slot.trajectory),
                age_frames=slot.age_frames,
            )
            for slot in self._slots.values()
            if slot.missed_frames == 0
        ]
