"""Independent tests for ColorShapeDetector, IoUCentroidTracker, and SpatialMonitor."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from drone_analyst.vision.detector import ColorShapeDetector, VisualDetection
from drone_analyst.vision.spatial import (
    PerimeterLine,
    SpatialMonitor,
    ZoneDefinition,
    point_in_polygon,
)
from drone_analyst.vision.tracker import IoUCentroidTracker, compute_iou


def test_color_shape_detector_finds_person_forklift_and_truck():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (20, 40), (50, 110), (25, 25, 220), -1)     # crimson -> person
    cv2.rectangle(frame, (100, 80), (170, 130), (20, 195, 235), -1)  # amber -> forklift
    cv2.rectangle(frame, (210, 150), (295, 200), (215, 95, 25), -1)  # cobalt -> truck
    detections = ColorShapeDetector().detect(frame)
    assert {d.class_name for d in detections} == {"person", "forklift", "truck"}
    assert all(0.5 <= d.confidence <= 0.99 for d in detections)


def test_iou_centroid_tracker_continuity_and_drop():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    tracker = IoUCentroidTracker(max_center_distance=60.0, max_missed_frames=2)
    t1 = tracker.update([VisualDetection((10, 10, 40, 60), 0.9, 0, "person")])
    t2 = tracker.update([VisualDetection((16, 12, 46, 62), 0.9, 0, "person")])
    assert t1[0].track_id == t2[0].track_id
    assert t2[0].age_frames == 2
    assert len(t2[0].trajectory) == 2

    # Missing for > max_missed_frames drops track and assigns new ID on re-appearance
    for _ in range(3):
        tracker.update([])
    t3 = tracker.update([VisualDetection((16, 12, 46, 62), 0.9, 0, "person")])
    assert t3[0].track_id != t1[0].track_id


def test_spatial_monitor_zone_dwell_line_and_near_miss():
    poly = [(100.0, 100.0), (250.0, 100.0), (250.0, 250.0), (100.0, 250.0)]
    assert point_in_polygon((150.0, 150.0), poly) is True
    assert point_in_polygon((20.0, 20.0), poly) is False

    zone = ZoneDefinition("restricted_zone", poly, {"person"}, dwell_seconds=3.0)
    line = PerimeterLine("gate_line", (90.0, 50.0), (90.0, 260.0), {"person"})
    monitor = SpatialMonitor([zone], [line], near_miss_distance_px=60.0)
    tracker = IoUCentroidTracker()

    # Frame 1: outside zone & left of line
    tr = tracker.update([VisualDetection((50, 140, 70, 180), 0.9, 0, "person")])
    assert monitor.evaluate(tr, timestamp=100.0) == []

    # Frame 2: crossed gate_line and entered restricted_zone
    tr = tracker.update([VisualDetection((120, 140, 140, 180), 0.9, 0, "person")])
    ev2 = monitor.evaluate(tr, timestamp=101.0)
    assert {e.event_type for e in ev2} == {"zone_enter", "line_cross"}

    # Frame 3: still inside + approaching forklift -> dwell & near_miss
    tr = tracker.update(
        [
            VisualDetection((122, 140, 142, 180), 0.9, 0, "person"),
            VisualDetection((145, 140, 185, 180), 0.9, 1, "forklift"),
        ]
    )
    ev3 = monitor.evaluate(tr, timestamp=104.5)
    assert {e.event_type for e in ev3} == {"dwell", "near_miss"}
    assert monitor.active_zones(tr) == ["restricted_zone"]

    # Frame 4: person exits zone -> zone_exit & active_zones becomes empty
    tr = tracker.update([VisualDetection((40, 140, 60, 180), 0.9, 0, "person")])
    ev4 = monitor.evaluate(tr, timestamp=106.0)
    assert any(e.event_type == "zone_exit" for e in ev4)
    assert monitor.active_zones(tr) == []

    # Frame 5: person re-enters zone -> zone_enter & active_zones reports zone again
    tr = tracker.update([VisualDetection((125, 140, 145, 180), 0.9, 0, "person")])
    ev5 = monitor.evaluate(tr, timestamp=107.0)
    assert any(e.event_type == "zone_enter" for e in ev5)
    assert monitor.active_zones(tr) == ["restricted_zone"]
