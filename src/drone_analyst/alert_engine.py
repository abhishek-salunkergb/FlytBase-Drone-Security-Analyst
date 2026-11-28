"""Deterministic, verifiable security alert rule engine with timezone & deduplication.

The LLM is never the sole authority for triggering security alerts. Every alert
is evaluated deterministically from frame timestamps (in configured timezone),
drone telemetry/zone context, spatial geometry transitions, and object history.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from drone_analyst.config import SecurityRulesConfig
from drone_analyst.models import DetectedObject, SecurityAlert, SecurityEvent
from drone_analyst.vision.spatial import SpatialTransition


@dataclass(slots=True)
class _VehicleHistoryState:
    sightings: list[tuple[float, str, str, int | None]] = field(default_factory=list)
    last_seen_ts: float = 0.0
    last_track_id: int | None = None


def is_restricted_hour(
    timestamp: float,
    start_hour: int,
    end_hour: int,
    tz_name: str = "UTC",
) -> bool:
    """Return True if local hour in `tz_name` falls inside [start_hour, end_hour)."""
    hour = datetime.fromtimestamp(timestamp, tz=ZoneInfo(tz_name)).hour
    if start_hour == end_hour:
        return True
    if start_hour < end_hour:
        return start_hour <= hour < end_hour
    return hour >= start_hour or hour < end_hour


class SecurityAlertEngine:
    """Evaluates deterministic security rules and suppresses duplicate alert spam."""

    def __init__(self, config: SecurityRulesConfig | None = None) -> None:
        self.config = config or SecurityRulesConfig()
        self._last_alert_ts: dict[str, float] = {}
        self._loiter_start: dict[tuple[str, str], float] = {}
        self._loiter_alerted: set[tuple[str, str]] = set()
        self._vehicle_history: dict[str, _VehicleHistoryState] = {}

    def _can_emit(self, dedup_key: str, timestamp: float) -> bool:
        last = self._last_alert_ts.get(dedup_key)
        if last is not None and (timestamp - last) < self.config.alert_cooldown_seconds:
            return False
        self._last_alert_ts[dedup_key] = timestamp
        return True

    def _make_alert(
        self,
        session_id: str,
        rule_name: str,
        severity: str,
        zone: str,
        timestamp: float,
        title: str,
        description: str,
        evidence: dict,
        dedup_key: str,
        frame_ids: list[str],
    ) -> SecurityAlert | None:
        if not self._can_emit(dedup_key, timestamp):
            return None
        return SecurityAlert(
            alert_id=f"ALT-{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            rule_name=rule_name,
            severity=severity,  # type: ignore[arg-type]
            zone=zone,
            timestamp=timestamp,
            title=title,
            description=description,
            evidence=evidence,
            dedup_key=dedup_key,
            frame_ids=frame_ids,
        )

    def evaluate_frame(
        self,
        session_id: str,
        frame_id: str,
        timestamp: float,
        zone: str,
        objects: list[DetectedObject],
        spatial_events: list[SpatialTransition],
    ) -> tuple[list[SecurityEvent], list[SecurityAlert]]:
        """Evaluate all deterministic rules for one processed frame."""
        sec_events: list[SecurityEvent] = []
        alerts: list[SecurityAlert] = []
        transitioned_tids: set[int] = set()

        # 1. Process spatial transitions from SpatialMonitor
        active_loiter_keys: set[tuple[str, str]] = set()
        for ev in spatial_events:
            if ev.track_id is not None:
                transitioned_tids.add(ev.track_id)
            ev_zone = str(ev.metadata.get("zone") or ev.metadata.get("line") or ev.zone or zone)
            severity = "low"
            if ev.event_type == "dwell":
                severity = "high"
            elif ev.event_type == "near_miss":
                severity = "critical"
            elif ev.event_type == "zone_enter" and ev_zone in self.config.restricted_zones:
                severity = "high"
            elif ev.event_type == "line_cross":
                severity = "medium"

            sec_events.append(
                SecurityEvent(
                    event_id=f"EVT-{uuid.uuid4().hex[:10]}",
                    session_id=session_id,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    event_type=ev.event_type,
                    zone=ev_zone,
                    track_id=ev.track_id,
                    class_name=ev.class_name,
                    severity=severity,  # type: ignore[arg-type]
                    message=ev.message,
                    metadata=dict(ev.metadata),
                )
            )

            if ev.event_type == "zone_exit" and ev.track_id is not None:
                exit_key = (ev_zone, f"track_{ev.track_id}")
                self._loiter_start.pop(exit_key, None)
                self._loiter_alerted.discard(exit_key)

            if ev.event_type == "near_miss" and self.config.near_miss_enabled:
                pair = tuple(ev.metadata.get("track_ids", [ev.track_id]))
                dedup = f"near_miss:{ev_zone}:{pair}"
                alt = self._make_alert(
                    session_id=session_id,
                    rule_name="safety_near_miss",
                    severity="critical",
                    zone=ev_zone,
                    timestamp=timestamp,
                    title=f"Safety near-miss in {ev_zone}",
                    description=ev.message,
                    evidence={"source": "SpatialMonitor", **ev.metadata},
                    dedup_key=dedup,
                    frame_ids=[frame_id],
                )
                if alt:
                    alerts.append(alt)

            elif ev.event_type == "line_cross" and self.config.line_cross_enabled:
                dedup = f"line_cross:{ev_zone}:{ev.track_id}"
                alt = self._make_alert(
                    session_id=session_id,
                    rule_name="perimeter_line_cross",
                    severity="medium",
                    zone=ev_zone,
                    timestamp=timestamp,
                    title=f"Perimeter line crossed ({ev_zone})",
                    description=ev.message,
                    evidence={"track_id": ev.track_id, "class_name": ev.class_name, **ev.metadata},
                    dedup_key=dedup,
                    frame_ids=[frame_id],
                )
                if alt:
                    alerts.append(alt)

            elif ev.event_type == "dwell" and (ev.class_name or "") in self.config.loitering_classes:
                spatial_lkey = (
                    (ev_zone, f"track_{ev.track_id}")
                    if ev.track_id is not None
                    else (ev_zone, ev.class_name or "person")
                )
                active_loiter_keys.add(spatial_lkey)
                self._loiter_start.setdefault(spatial_lkey, timestamp)
                if spatial_lkey not in self._loiter_alerted:
                    # Mark as alerted for the active dwell episode even if cooldown drops repeat alerts
                    self._loiter_alerted.add(spatial_lkey)
                    dedup = f"loitering:{ev_zone}:{spatial_lkey[1]}"
                    alt = self._make_alert(
                        session_id=session_id,
                        rule_name="person_loitering",
                        severity="high",
                        zone=ev_zone,
                        timestamp=timestamp,
                        title=f"Person loitering in {ev_zone}",
                        description=ev.message,
                        evidence={
                            "track_id": ev.track_id,
                            "threshold_seconds": ev.metadata.get("threshold_seconds"),
                            "source": "SpatialMonitor",
                        },
                        dedup_key=dedup,
                        frame_ids=[frame_id],
                    )
                    if alt:
                        alerts.append(alt)

        # 2. Always preserve object_observed events and evaluate object/history rules
        for obj in objects:
            entity_key = (
                f"track_{obj.track_id}"
                if obj.track_id is not None
                else (obj.probable_match_id or obj.descriptor or obj.class_name)
            )

            sec_events.append(
                SecurityEvent(
                    event_id=f"EVT-{uuid.uuid4().hex[:10]}",
                    session_id=session_id,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    event_type="object_observed",
                    zone=zone,
                    track_id=obj.track_id,
                    probable_match_id=obj.probable_match_id,
                    class_name=obj.class_name,
                    severity="medium" if zone in self.config.restricted_zones else "low",
                    message=f"Observed {obj.descriptor or obj.class_name} in {zone} ({obj.match_type})",
                    metadata={
                        "match_type": obj.match_type,
                        "match_confidence": obj.match_confidence,
                        "match_evidence": obj.match_evidence,
                    },
                )
            )

            if obj.class_name == "person" and zone in self.config.restricted_zones:
                dedup = f"restricted_zone_person:{zone}:{entity_key}"
                alt = self._make_alert(
                    session_id=session_id,
                    rule_name="restricted_zone_person",
                    severity="high",
                    zone=zone,
                    timestamp=timestamp,
                    title=f"Person detected in restricted zone '{zone}'",
                    description=f"Person ({entity_key}) observed in restricted zone '{zone}'.",
                    evidence={
                        "zone": zone,
                        "track_id": obj.track_id,
                        "probable_match_id": obj.probable_match_id,
                        "match_type": obj.match_type,
                    },
                    dedup_key=dedup,
                    frame_ids=[frame_id],
                )
                if alt:
                    alerts.append(alt)

            if obj.class_name in self.config.loitering_classes:
                l_key = (zone, entity_key)
                active_loiter_keys.add(l_key)
                started = self._loiter_start.setdefault(l_key, timestamp)
                dwell_sec = timestamp - started
                if (
                    dwell_sec >= self.config.loitering_threshold_seconds
                    and l_key not in self._loiter_alerted
                ):
                    self._loiter_alerted.add(l_key)
                    dedup = f"loitering:{zone}:{entity_key}"
                    alt = self._make_alert(
                        session_id=session_id,
                        rule_name="person_loitering",
                        severity="high",
                        zone=zone,
                        timestamp=timestamp,
                        title=f"Loitering detected in '{zone}'",
                        description=(
                            f"{obj.class_name.title()} ({entity_key}) remained in '{zone}' for "
                            f"{dwell_sec:.1f}s (threshold {self.config.loitering_threshold_seconds:.1f}s)."
                        ),
                        evidence={
                            "zone": zone,
                            "dwell_seconds": round(dwell_sec, 2),
                            "threshold_seconds": self.config.loitering_threshold_seconds,
                            "entity_key": entity_key,
                        },
                        dedup_key=dedup,
                        frame_ids=[frame_id],
                    )
                    if alt:
                        alerts.append(alt)

            if (
                self.config.restricted_hours_enabled
                and obj.class_name in self.config.restricted_hours_classes
                and is_restricted_hour(
                    timestamp,
                    self.config.restricted_hours_start,
                    self.config.restricted_hours_end,
                    tz_name=self.config.restricted_hours_timezone,
                )
            ):
                tz_obj = ZoneInfo(self.config.restricted_hours_timezone)
                local_hm = datetime.fromtimestamp(timestamp, tz=tz_obj).strftime(
                    f"%H:%M {self.config.restricted_hours_timezone}"
                )
                dedup = f"restricted_hours:{zone}:{obj.class_name}:{entity_key}"
                alt = self._make_alert(
                    session_id=session_id,
                    rule_name="restricted_hours_activity",
                    severity="high",
                    zone=zone,
                    timestamp=timestamp,
                    title=f"Restricted-hours activity ({obj.class_name}) in '{zone}'",
                    description=(
                        f"{obj.descriptor or obj.class_name} detected at {local_hm} during "
                        f"restricted hours ({self.config.restricted_hours_start:02d}:00-"
                        f"{self.config.restricted_hours_end:02d}:00 {self.config.restricted_hours_timezone})."
                    ),
                    evidence={
                        "timestamp_local": local_hm,
                        "timezone": self.config.restricted_hours_timezone,
                        "window": (
                            f"{self.config.restricted_hours_start:02d}:00-"
                            f"{self.config.restricted_hours_end:02d}:00"
                        ),
                        "zone": zone,
                        "class_name": obj.class_name,
                    },
                    dedup_key=dedup,
                    frame_ids=[frame_id],
                )
                if alt:
                    alerts.append(alt)

            if (
                self.config.repeated_vehicle_enabled
                and obj.class_name in self.config.vehicle_classes
            ):
                veh_key = obj.probable_match_id or obj.descriptor or obj.class_name
                state = self._vehicle_history.setdefault(veh_key, _VehicleHistoryState())
                is_distinct = False
                if not state.sightings:
                    is_distinct = True
                else:
                    gap_since_seen = timestamp - state.last_seen_ts
                    # Require elapsed disappearance gap >= reentry_gap_seconds for the same
                    # entity so brief tracker flicker (track_id reset) never triggers false re-entry.
                    if gap_since_seen >= self.config.repeated_vehicle_reentry_gap_seconds:
                        is_distinct = True

                state.last_seen_ts = timestamp
                state.last_track_id = obj.track_id

                if is_distinct:
                    state.sightings.append((timestamp, zone, frame_id, obj.track_id))
                    if len(state.sightings) >= self.config.repeated_vehicle_min_observations:
                        dedup = f"repeated_vehicle:{veh_key}:{len(state.sightings)}"
                        alt = self._make_alert(
                            session_id=session_id,
                            rule_name="repeated_vehicle_entry",
                            severity="medium",
                            zone=zone,
                            timestamp=timestamp,
                            title=f"Repeated vehicle observation ({obj.descriptor or obj.class_name})",
                            description=(
                                f"Vehicle '{obj.descriptor or obj.class_name}' ({veh_key}) recorded "
                                f"{len(state.sightings)} separate observations (match_type={obj.match_type})."
                            ),
                            evidence={
                                "vehicle_key": veh_key,
                                "observation_count": len(state.sightings),
                                "match_type": obj.match_type,
                                "match_confidence": obj.match_confidence,
                                "match_evidence": obj.match_evidence,
                                "sighting_timestamps": [s[0] for s in state.sightings],
                                "sighting_zones": [s[1] for s in state.sightings],
                            },
                            dedup_key=dedup,
                            frame_ids=[s[2] for s in state.sightings],
                        )
                        if alt:
                            alerts.append(alt)

        for key in list(self._loiter_start):
            if key not in active_loiter_keys:
                self._loiter_start.pop(key, None)
                self._loiter_alerted.discard(key)

        return sec_events, alerts
