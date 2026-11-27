"""Simulated drone telemetry generator and timestamp-based frame associator.

Explicit association assumptions:
1. Video frame timestamps and telemetry timestamps share a synchronized UTC epoch clock.
2. When associating a frame timestamp `t` with a sorted telemetry stream, the nearest
   telemetry sample in time is selected via binary search (`bisect_left`), provided
   `|t_frame - t_telemetry| <= max_delta_seconds`.
3. If no telemetry sample exists within `max_delta_seconds`, association returns
   `(None, None)` rather than fabricating a stale location.
"""

from __future__ import annotations

from bisect import bisect_left
from math import atan2, degrees

from drone_analyst.config import SecurityRulesConfig, WaypointConfig
from drone_analyst.models import TelemetryRecord


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    d_lon = lon2 - lon1
    d_lat = lat2 - lat1
    if d_lon == 0 and d_lat == 0:
        return 0.0
    angle = degrees(atan2(d_lon, d_lat))
    return round((angle + 360.0) % 360.0, 1)


def simulate_telemetry_stream(
    start_timestamp: float,
    duration_seconds: float,
    sample_interval_seconds: float = 1.0,
    config: SecurityRulesConfig | None = None,
    fixed_zone: str | None = None,
) -> list[TelemetryRecord]:
    """Generate a deterministic simulated drone patrol telemetry stream."""
    if duration_seconds < 0:
        raise ValueError("duration_seconds must be >= 0")
    if sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be > 0")

    cfg = config or SecurityRulesConfig()
    waypoints = cfg.waypoints or [
        WaypointConfig("main_gate", 18.5204, 73.8567, 30.0, "PATROL"),
        WaypointConfig("perimeter_north", 18.5212, 73.8574, 38.0, "PATROL"),
        WaypointConfig("restricted_zone", 18.5218, 73.8581, 32.0, "HOVER_INSPECT"),
        WaypointConfig("loading_bay", 18.5209, 73.8588, 28.0, "TRANSIT"),
    ]
    if fixed_zone:
        matching = [wp for wp in waypoints if wp.zone == fixed_zone]
        if matching:
            waypoints = matching
        else:
            waypoints = [WaypointConfig(fixed_zone, waypoints[0].lat, waypoints[0].lon, cfg.default_altitude_m, "HOVER_INSPECT")]

    num_samples = max(1, int(duration_seconds / sample_interval_seconds) + 1)
    records: list[TelemetryRecord] = []
    n_wp = len(waypoints)
    segment_len = max(1, num_samples // n_wp)

    for idx in range(num_samples):
        ts = start_timestamp + idx * sample_interval_seconds
        wp_idx = min(n_wp - 1, idx // segment_len) if n_wp > 1 else 0
        next_idx = (wp_idx + 1) % n_wp
        wp = waypoints[wp_idx]
        nxt = waypoints[next_idx]
        frac = ((idx % segment_len) / segment_len) if segment_len > 0 and n_wp > 1 else 0.0
        # Smooth linear interpolation along patrol leg when moving between waypoints
        lat = wp.lat + (nxt.lat - wp.lat) * frac * 0.35
        lon = wp.lon + (nxt.lon - wp.lon) * frac * 0.35
        alt = wp.altitude_m + (0.5 if idx % 2 == 0 else -0.5)
        heading = _bearing_deg(wp.lat, wp.lon, nxt.lat, nxt.lon)
        records.append(
            TelemetryRecord(
                timestamp=round(ts, 3),
                drone_id=cfg.drone_id,
                lat=round(lat, 6),
                lon=round(lon, 6),
                zone=wp.zone,
                altitude_m=round(alt, 2),
                flight_status=wp.flight_status,
                heading_deg=heading,
            )
        )
    return records


def associate_telemetry(
    frame_timestamp: float,
    telemetry_stream: list[TelemetryRecord],
    max_delta_seconds: float = 5.0,
) -> tuple[TelemetryRecord | None, float | None]:
    """Associate a frame timestamp with the closest telemetry record within tolerance."""
    if not telemetry_stream:
        return None, None

    ordered = sorted(telemetry_stream, key=lambda r: r.timestamp)
    timestamps = [r.timestamp for r in ordered]
    pos = bisect_left(timestamps, frame_timestamp)

    candidates: list[TelemetryRecord] = []
    if pos < len(ordered):
        candidates.append(ordered[pos])
    if pos > 0:
        candidates.append(ordered[pos - 1])

    best = min(candidates, key=lambda r: abs(r.timestamp - frame_timestamp))
    delta = round(abs(best.timestamp - frame_timestamp), 4)
    if delta > max_delta_seconds:
        return None, delta
    return best, delta
