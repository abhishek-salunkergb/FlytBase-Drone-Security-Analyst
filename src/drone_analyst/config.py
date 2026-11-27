"""Configuration loader for security rules, spatial zones, telemetry, and providers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv

from drone_analyst.vision.spatial import PerimeterLine, ZoneDefinition

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)


def resolve_project_path(value: str | Path, *, must_stay_within_root: bool = False) -> Path:
    """Resolve a path relative to project ROOT, optionally enforcing ROOT confinement."""
    path = Path(value)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    if must_stay_within_root and not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Path '{value}' escapes the project workspace boundary")
    return resolved


@dataclass(slots=True)
class WaypointConfig:
    zone: str
    lat: float
    lon: float
    altitude_m: float
    flight_status: str = "PATROL"


@dataclass(slots=True)
class SecurityRulesConfig:
    restricted_zones: set[str] = field(default_factory=lambda: {"restricted_zone"})
    loitering_threshold_seconds: float = 2.0
    loitering_classes: set[str] = field(default_factory=lambda: {"person"})
    restricted_hours_enabled: bool = True
    restricted_hours_timezone: str = "UTC"
    restricted_hours_start: int = 22
    restricted_hours_end: int = 6
    restricted_hours_classes: set[str] = field(
        default_factory=lambda: {"person", "car", "truck", "forklift", "vehicle"}
    )
    repeated_vehicle_enabled: bool = True
    repeated_vehicle_min_observations: int = 2
    repeated_vehicle_reentry_gap_seconds: float = 15.0
    vehicle_classes: set[str] = field(
        default_factory=lambda: {"car", "truck", "van", "forklift", "vehicle"}
    )
    near_miss_enabled: bool = True
    near_miss_distance_px: float = 80.0
    line_cross_enabled: bool = True
    alert_cooldown_seconds: float = 30.0
    drone_id: str = "flyt-drone-01"
    default_altitude_m: float = 35.0
    max_association_delta_seconds: float = 5.0
    waypoints: list[WaypointConfig] = field(default_factory=list)
    spatial_zones: list[ZoneDefinition] = field(default_factory=list)
    perimeter_lines: list[PerimeterLine] = field(default_factory=list)


def load_security_config(path: str | Path | None = None) -> SecurityRulesConfig:
    """Load security rules, spatial zones, and telemetry defaults from YAML."""
    cfg_path = resolve_project_path(
        path or os.getenv("SECURITY_RULES_CONFIG", "configs/security_rules.yaml")
    )
    if not cfg_path.exists():
        return SecurityRulesConfig(
            waypoints=[
                WaypointConfig("main_gate", 18.5204, 73.8567, 30.0, "PATROL"),
                WaypointConfig("restricted_zone", 18.5218, 73.8581, 32.0, "HOVER_INSPECT"),
            ]
        )
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    loitering = raw.get("loitering", {})
    restricted_hours = raw.get("restricted_hours", {})
    tz_name = str(restricted_hours.get("timezone", "UTC"))
    ZoneInfo(tz_name)  # Validate timezone eagerly
    repeated_vehicle = raw.get("repeated_vehicle", {})
    telemetry = raw.get("telemetry_defaults", {})

    waypoints = [
        WaypointConfig(
            zone=str(wp["zone"]),
            lat=float(wp["lat"]),
            lon=float(wp["lon"]),
            altitude_m=float(wp.get("altitude_m", 35.0)),
            flight_status=str(wp.get("flight_status", "PATROL")),
        )
        for wp in telemetry.get("waypoints", [])
    ]

    spatial_zones = [
        ZoneDefinition(
            name=str(z["name"]),
            points=[(float(p[0]), float(p[1])) for p in z["points"]],
            classes={str(c).lower() for c in z.get("classes", [])},
            dwell_seconds=float(z.get("dwell_seconds", 0.0)),
        )
        for z in raw.get("spatial_zones", [])
    ]

    perimeter_lines = [
        PerimeterLine(
            name=str(line["name"]),
            start=(float(line["start"][0]), float(line["start"][1])),
            end=(float(line["end"][0]), float(line["end"][1])),
            classes={str(c).lower() for c in line.get("classes", [])},
        )
        for line in raw.get("perimeter_lines", [])
    ]

    return SecurityRulesConfig(
        restricted_zones=set(raw.get("restricted_zones", ["restricted_zone"])),
        loitering_threshold_seconds=float(loitering.get("threshold_seconds", 2.0)),
        loitering_classes=set(loitering.get("classes", ["person"])),
        restricted_hours_enabled=bool(restricted_hours.get("enabled", True)),
        restricted_hours_timezone=tz_name,
        restricted_hours_start=int(restricted_hours.get("start_hour", 22)),
        restricted_hours_end=int(restricted_hours.get("end_hour", 6)),
        restricted_hours_classes=set(
            restricted_hours.get("classes", ["person", "car", "truck", "forklift", "vehicle"])
        ),
        repeated_vehicle_enabled=bool(repeated_vehicle.get("enabled", True)),
        repeated_vehicle_min_observations=int(repeated_vehicle.get("min_observations", 2)),
        repeated_vehicle_reentry_gap_seconds=float(
            repeated_vehicle.get("reentry_gap_seconds", 15.0)
        ),
        vehicle_classes=set(
            repeated_vehicle.get("vehicle_classes", ["car", "truck", "van", "forklift", "vehicle"])
        ),
        near_miss_enabled=bool(raw.get("near_miss", {}).get("enabled", True)),
        near_miss_distance_px=float(raw.get("near_miss", {}).get("distance_px", 80.0)),
        line_cross_enabled=bool(raw.get("line_cross", {}).get("enabled", True)),
        alert_cooldown_seconds=float(raw.get("alert_cooldown_seconds", 30.0)),
        drone_id=str(telemetry.get("drone_id", "flyt-drone-01")),
        default_altitude_m=float(telemetry.get("default_altitude_m", 35.0)),
        max_association_delta_seconds=float(
            telemetry.get("max_association_delta_seconds", 5.0)
        ),
        waypoints=waypoints,
        spatial_zones=spatial_zones,
        perimeter_lines=perimeter_lines,
    )


def get_db_path() -> Path:
    return resolve_project_path(os.getenv("DRONE_ANALYST_DB_PATH", "data/drone_security.db"))
