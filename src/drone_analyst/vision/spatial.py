"""Independent spatial geometry and timestamp-driven zone/line/proximity analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Any

from drone_analyst.vision.tracker import TrackedObject


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    if len(polygon) < 3:
        return False
    px, py = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_intersect:
                inside = not inside
    return inside


def signed_line_side(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    """2D cross-product orientation of `point` relative to directed segment `start -> end`."""
    return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])


@dataclass(frozen=True, slots=True)
class ZoneDefinition:
    """Polygon zone with monitored object classes and loitering threshold."""

    name: str
    points: list[tuple[float, float]]
    classes: set[str] = field(default_factory=set)
    dwell_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class PerimeterLine:
    """Directed boundary line for crossing detection."""

    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    classes: set[str] = field(default_factory=set)


@dataclass(slots=True)
class SpatialTransition:
    """Deterministic spatial event emitted from tracked object geometry and frame timestamps."""

    event_type: str  # "zone_enter", "zone_exit", "dwell", "line_cross", "near_miss"
    zone: str
    track_id: int | None
    class_name: str | None
    timestamp: float
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


class SpatialMonitor:
    """Evaluates zone enter/exit/dwell, perimeter line crossings, and vehicle-person proximity."""

    def __init__(
        self,
        zones: list[ZoneDefinition] | None = None,
        lines: list[PerimeterLine] | None = None,
        near_miss_distance_px: float = 75.0,
        near_miss_cooldown_seconds: float = 5.0,
    ) -> None:
        self.zones = zones or []
        self.lines = lines or []
        self.near_miss_distance_px = near_miss_distance_px
        self.near_miss_cooldown_seconds = near_miss_cooldown_seconds
        self._inside_zone: dict[tuple[int, str], bool] = {}
        self._entered_at: dict[tuple[int, str], float] = {}
        self._dwell_fired: set[tuple[int, str]] = set()
        self._prev_side: dict[tuple[int, str], float] = {}
        self._last_near_miss: dict[tuple[int, int], float] = {}

    def evaluate(self, tracks: list[TrackedObject], timestamp: float) -> list[SpatialTransition]:
        """Evaluate spatial rules for `tracks` at explicit video/telemetry `timestamp`."""
        events: list[SpatialTransition] = []
        active_ids = {t.track_id for t in tracks}

        for track in tracks:
            cls = track.detection.class_name
            for zone in self.zones:
                if zone.classes and cls not in zone.classes:
                    continue
                key = (track.track_id, zone.name)
                inside = point_in_polygon(track.center, zone.points)
                was_inside = self._inside_zone.get(key, False)
                if inside and not was_inside:
                    self._entered_at[key] = timestamp
                    events.append(
                        SpatialTransition(
                            event_type="zone_enter",
                            zone=zone.name,
                            track_id=track.track_id,
                            class_name=cls,
                            timestamp=timestamp,
                            message=f"{cls} #{track.track_id} entered {zone.name}",
                            metadata={"zone": zone.name},
                        )
                    )
                elif was_inside and not inside:
                    entered = self._entered_at.pop(key, timestamp)
                    self._dwell_fired.discard(key)
                    events.append(
                        SpatialTransition(
                            event_type="zone_exit",
                            zone=zone.name,
                            track_id=track.track_id,
                            class_name=cls,
                            timestamp=timestamp,
                            message=f"{cls} #{track.track_id} exited {zone.name}",
                            metadata={"zone": zone.name, "dwell_seconds": round(timestamp - entered, 2)},
                        )
                    )
                if inside and zone.dwell_seconds > 0 and key not in self._dwell_fired:
                    entered = self._entered_at.get(key, timestamp)
                    elapsed = timestamp - entered
                    if elapsed >= zone.dwell_seconds:
                        self._dwell_fired.add(key)
                        events.append(
                            SpatialTransition(
                                event_type="dwell",
                                zone=zone.name,
                                track_id=track.track_id,
                                class_name=cls,
                                timestamp=timestamp,
                                message=f"{cls} #{track.track_id} dwelled {elapsed:.1f}s in {zone.name}",
                                metadata={
                                    "zone": zone.name,
                                    "dwell_seconds": round(elapsed, 2),
                                    "threshold_seconds": zone.dwell_seconds,
                                },
                            )
                        )
                self._inside_zone[key] = inside

            for line in self.lines:
                if line.classes and cls not in line.classes:
                    continue
                lkey = (track.track_id, line.name)
                side = signed_line_side(track.center, line.start, line.end)
                prev = self._prev_side.get(lkey)
                if prev is not None and prev != 0.0 and side != 0.0 and (prev > 0) != (side > 0):
                    events.append(
                        SpatialTransition(
                            event_type="line_cross",
                            zone=line.name,
                            track_id=track.track_id,
                            class_name=cls,
                            timestamp=timestamp,
                            message=f"{cls} #{track.track_id} crossed {line.name}",
                            metadata={"line": line.name},
                        )
                    )
                self._prev_side[lkey] = side

        events.extend(self._check_near_misses(tracks, timestamp))
        self._prune_inactive(active_ids)
        return events

    def active_zones(self, tracks: list[TrackedObject]) -> list[str]:
        """Return configured zone names currently occupied by at least one tracked object."""
        occupied: list[str] = []
        for zone in self.zones:
            for track in tracks:
                cls = track.detection.class_name
                if zone.classes and cls not in zone.classes:
                    continue
                if self._inside_zone.get((track.track_id, zone.name), False):
                    occupied.append(zone.name)
                    break
        return occupied

    def _check_near_misses(
        self, tracks: list[TrackedObject], timestamp: float
    ) -> list[SpatialTransition]:
        out: list[SpatialTransition] = []
        vehicle_types = {"forklift", "truck", "car", "van", "vehicle"}
        for i, first in enumerate(tracks):
            for second in tracks[i + 1 :]:
                c1, c2 = first.detection.class_name, second.detection.class_name
                if not ((c1 == "person" and c2 in vehicle_types) or (c2 == "person" and c1 in vehicle_types)):
                    continue
                dist = hypot(first.center[0] - second.center[0], first.center[1] - second.center[1])
                if dist > self.near_miss_distance_px:
                    continue
                pair = (min(first.track_id, second.track_id), max(first.track_id, second.track_id))
                last_ts = self._last_near_miss.get(pair)
                if last_ts is not None and (timestamp - last_ts) < self.near_miss_cooldown_seconds:
                    continue
                # Check approaching motion when trajectory history is available
                if len(first.trajectory) >= 2 and len(second.trajectory) >= 2:
                    prev_dist = hypot(
                        first.trajectory[-2][0] - second.trajectory[-2][0],
                        first.trajectory[-2][1] - second.trajectory[-2][1],
                    )
                    if dist > prev_dist:
                        continue
                self._last_near_miss[pair] = timestamp
                out.append(
                    SpatialTransition(
                        event_type="near_miss",
                        zone="proximity",
                        track_id=first.track_id,
                        class_name=c1,
                        timestamp=timestamp,
                        message=f"Near-miss between {c1} #{first.track_id} and {c2} #{second.track_id} ({dist:.1f}px)",
                        metadata={"track_ids": list(pair), "distance_px": round(dist, 1)},
                    )
                )
        return out

    def _prune_inactive(self, active_ids: set[int]) -> None:
        for state_map in (self._inside_zone, self._entered_at, self._prev_side):
            for key in list(state_map):
                if key[0] not in active_ids:
                    state_map.pop(key, None)
        self._dwell_fired = {k for k in self._dwell_fired if k[0] in active_ids}
