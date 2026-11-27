"""Typed domain models for drone telemetry, frame indexing, tracking, and alerts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_iso(ts: float) -> str:
    """Format a UTC epoch timestamp as an ISO-8601 string."""
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


class TelemetryRecord(BaseModel):
    """Simulated or ingested drone telemetry sample."""

    timestamp: float
    timestamp_iso: str = ""
    drone_id: str = "flyt-drone-01"
    lat: float
    lon: float
    zone: str
    altitude_m: float
    flight_status: str
    heading_deg: float = 0.0

    def model_post_init(self, __context: Any) -> None:
        if not self.timestamp_iso:
            self.timestamp_iso = utc_iso(self.timestamp)


class DetectedObject(BaseModel):
    """An object observed in a frame, with explicit track vs. probable-match provenance."""

    track_id: int | None = None
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float] | None = None
    descriptor: str = ""
    match_type: Literal["confirmed_track", "probable_match", "unlinked"] = "unlinked"
    probable_match_id: str | None = None
    match_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    match_evidence: str | None = None


class FrameRecord(BaseModel):
    """Indexed video or simulated frame record persisted in SQLite."""

    frame_id: str
    session_id: str
    frame_number: int
    timestamp: float
    timestamp_iso: str = ""
    description: str
    vlm_status: Literal["ok", "unavailable", "simulated", "cv_only", "error"] = "cv_only"
    vlm_error: str | None = None
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    zone: str = "unknown"
    telemetry: TelemetryRecord | None = None
    telemetry_delta_sec: float | None = None
    event_refs: list[str] = Field(default_factory=list)
    thumbnail_b64: str | None = None

    def model_post_init(self, __context: Any) -> None:
        if not self.timestamp_iso:
            self.timestamp_iso = utc_iso(self.timestamp)


class SecurityEvent(BaseModel):
    """Normalized security or analytics event associated with a frame."""

    event_id: str
    session_id: str
    frame_id: str
    timestamp: float
    timestamp_iso: str = ""
    event_type: str
    zone: str
    track_id: int | None = None
    probable_match_id: str | None = None
    class_name: str | None = None
    severity: Literal["low", "medium", "high", "critical"] = "low"
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.timestamp_iso:
            self.timestamp_iso = utc_iso(self.timestamp)


class SecurityAlert(BaseModel):
    """Verifiable, deduplicated security alert triggered by deterministic rules."""

    alert_id: str
    session_id: str
    rule_name: str
    severity: Literal["low", "medium", "high", "critical"]
    zone: str
    timestamp: float
    timestamp_iso: str = ""
    title: str
    description: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    dedup_key: str
    frame_ids: list[str] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if not self.timestamp_iso:
            self.timestamp_iso = utc_iso(self.timestamp)


class SessionSummary(BaseModel):
    """Grounded one-sentence and one-paragraph summary of a session."""

    session_id: str
    one_sentence: str
    one_paragraph: str
    stats: dict[str, Any] = Field(default_factory=dict)
