"""UI presentation helpers, system-health checks, and CSS styling for the dashboard."""

from __future__ import annotations

import html
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import streamlit as st

from drone_analyst.config import get_db_path, load_security_config
from drone_analyst.indexer import FrameIndexer
from drone_analyst.models import FrameRecord, SecurityAlert, SecurityEvent
from drone_analyst.vlm import get_vlm_provider_status

CUSTOM_CSS = """
<style>
/* App canvas & typography */
.stApp {
    background-color: #0A0F1C;
    color: #F8FAFC;
}
section[data-testid="stSidebar"] {
    background-color: #0E1525;
    border-right: 1px solid #1E293B;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1440px;
}

/* Brand block */
.fb-brand {
    padding: 0.35rem 0 0.85rem 0;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 0.75rem;
}
.fb-brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #22D3EE;
    margin: 0;
}
.fb-brand-sub {
    font-size: 0.74rem;
    color: #94A3B8;
    margin-top: 0.15rem;
    letter-spacing: 0.04em;
}

/* Panels & cards */
.fb-panel {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 8px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.75rem;
}
.fb-kpi-card {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-top: 2px solid #06B6D4;
    border-radius: 8px;
    padding: 0.8rem 1rem;
}
.fb-kpi-card.warn { border-top-color: #F59E0B; }
.fb-kpi-card.crit { border-top-color: #EF4444; }
.fb-kpi-card.ok { border-top-color: #10B981; }
.fb-kpi-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}
.fb-kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.2;
}
.fb-kpi-sub {
    font-size: 0.75rem;
    color: #94A3B8;
    margin-top: 0.25rem;
}

/* Badges */
.fb-badge {
    display: inline-block;
    padding: 0.14rem 0.5rem;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    border: 1px solid transparent;
}
.fb-badge-cyan { background: rgba(6, 182, 212, 0.14); color: #22D3EE; border-color: rgba(34, 211, 238, 0.35); }
.fb-badge-ok { background: rgba(16, 185, 129, 0.14); color: #34D399; border-color: rgba(52, 211, 153, 0.35); }
.fb-badge-warn { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border-color: rgba(251, 191, 36, 0.35); }
.fb-badge-crit { background: rgba(239, 68, 68, 0.16); color: #F87171; border-color: rgba(248, 113, 113, 0.4); }
.fb-badge-muted { background: rgba(148, 163, 184, 0.12); color: #CBD5E1; border-color: rgba(148, 163, 184, 0.25); }

/* Health rows */
.fb-health-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.35rem 0;
    border-bottom: 1px solid #1E293B;
    font-size: 0.78rem;
}
.fb-health-row:last-child { border-bottom: none; }
.fb-health-label { color: #CBD5E1; }

/* Alert card */
.fb-alert-card {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-left: 3px solid #06B6D4;
    border-radius: 6px;
    padding: 0.7rem 0.85rem;
    margin-bottom: 0.5rem;
}
.fb-alert-card.critical { border-left-color: #EF4444; }
.fb-alert-card.high { border-left-color: #F59E0B; }
.fb-alert-card.medium { border-left-color: #06B6D4; }
.fb-alert-card.low { border-left-color: #64748B; }
.fb-meta {
    font-size: 0.76rem;
    color: #94A3B8;
}
</style>
"""


@dataclass(slots=True)
class SessionKPIs:
    """Real session KPIs derived strictly from stored SQLite records."""

    active_tracks: int
    confirmed_track_obs: int
    probable_match_obs: int
    events_detected: int
    transition_events: int
    open_alerts: int
    critical_alerts: int
    high_alerts: int
    telemetry_coverage_pct: float
    telemetry_samples: int
    total_frames: int
    max_telemetry_delta_sec: float | None


@dataclass(slots=True)
class SystemHealthStatus:
    """Live runtime health for sidebar diagnostics."""

    api_label: str
    api_state: str  # "ok", "warn", "crit"
    db_label: str
    db_state: str
    pipeline_label: str
    pipeline_state: str


def compute_session_kpis(
    frames: list[FrameRecord],
    events: list[SecurityEvent],
    alerts: list[SecurityAlert],
) -> SessionKPIs:
    """Compute operational KPIs directly from SQLite session records without fabrication."""
    entity_keys: set[str] = set()
    confirmed_obs = 0
    probable_obs = 0
    tel_count = 0
    deltas: list[float] = []

    for frame in frames:
        if frame.telemetry is not None:
            tel_count += 1
        if frame.telemetry_delta_sec is not None:
            deltas.append(frame.telemetry_delta_sec)
        for obj in frame.detected_objects:
            if obj.match_type == "confirmed_track":
                confirmed_obs += 1
            elif obj.match_type == "probable_match":
                probable_obs += 1
            if obj.probable_match_id:
                entity_keys.add(obj.probable_match_id)
            elif obj.track_id is not None:
                entity_keys.add(f"track:{obj.track_id}")
            else:
                entity_keys.add(f"obj:{obj.class_name}:{obj.descriptor}")

    total_frames = len(frames)
    coverage = round((tel_count / total_frames) * 100.0, 1) if total_frames > 0 else 0.0
    transition_events = sum(1 for e in events if e.event_type != "object_observed")
    critical_alerts = sum(1 for a in alerts if a.severity == "critical")
    high_alerts = sum(1 for a in alerts if a.severity == "high")

    return SessionKPIs(
        active_tracks=len(entity_keys),
        confirmed_track_obs=confirmed_obs,
        probable_match_obs=probable_obs,
        events_detected=len(events),
        transition_events=transition_events,
        open_alerts=len(alerts),
        critical_alerts=critical_alerts,
        high_alerts=high_alerts,
        telemetry_coverage_pct=coverage,
        telemetry_samples=tel_count,
        total_frames=total_frames,
        max_telemetry_delta_sec=max(deltas) if deltas else None,
    )


_ALLOWED_SECRET_KEYS = frozenset(
    {
        "VLM_PROVIDER",
        "VLM_MODEL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "DRONE_ANALYST_DB_PATH",
        "SECURITY_RULES_CONFIG",
        "API_HOST",
        "API_PORT",
        "DRONE_ANALYST_ENABLE_API_HEALTH",
        "DRONE_ANALYST_AUTO_SEED",
    }
)

_API_HEALTH_CACHE: dict[str, tuple[float, str, str]] = {}
_API_CACHE_ONLINE_TTL_SEC = 30.0
_API_CACHE_OFFLINE_TTL_SEC = 300.0


def sync_streamlit_secrets_to_env() -> None:
    """Populate unset environment variables from `st.secrets` without overwriting `.env` or OS env."""
    try:
        secrets_obj = st.secrets
        items = list(secrets_obj.items())
    except Exception:
        return

    for key, val in items:
        if key in _ALLOWED_SECRET_KEYS and isinstance(val, (str, int, float, bool)):
            cleaned = str(val).strip()
            if cleaned and not os.environ.get(key):
                os.environ[key] = cleaned
        elif isinstance(val, dict) or hasattr(val, "items"):
            try:
                nested_items = val.items()
            except Exception:
                continue
            for sub_key, sub_val in nested_items:
                if sub_key in _ALLOWED_SECRET_KEYS and isinstance(sub_val, (str, int, float, bool)):
                    cleaned = str(sub_val).strip()
                    if cleaned and not os.environ.get(sub_key):
                        os.environ[sub_key] = cleaned


def _is_cloud_standalone_runtime() -> bool:
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("STREAMLIT_CLOUD"):
        return True
    return str(Path(__file__).resolve()).startswith("/mount/src/")


def _check_api_endpoint(api_host: str, api_port: str, explicit: bool) -> tuple[str, str]:
    cache_key = f"{api_host}:{api_port}:{explicit}"
    now = time.monotonic()
    cached = _API_HEALTH_CACHE.get(cache_key)
    if cached is not None:
        cached_at, label, state = cached
        ttl = _API_CACHE_ONLINE_TTL_SEC if state == "ok" else _API_CACHE_OFFLINE_TTL_SEC
        if (now - cached_at) < ttl:
            return label, state

    url = f"http://{api_host}:{api_port}/health"
    try:
        with urllib.request.urlopen(url, timeout=0.15) as resp:
            if resp.status == 200:
                res = (f"ONLINE (:{api_port})", "ok")
            else:
                res = (f"DEGRADED ({resp.status})", "warn")
    except (urllib.error.URLError, TimeoutError, OSError):
        if explicit:
            res = (f"UNREACHABLE (:{api_port})", "warn")
        else:
            res = ("STANDALONE (Direct DB)", "cyan")
    _API_HEALTH_CACHE[cache_key] = (now, res[0], res[1])
    return res


def probe_system_health(indexer: FrameIndexer, check_api: bool = True) -> SystemHealthStatus:
    """Inspect real SQLite connectivity, optional FastAPI `/health`, and CV/VLM pipeline status."""
    db_path = Path(get_db_path())
    try:
        sessions_count = len(indexer.list_sessions())
        db_label = f"ONLINE ({sessions_count} sessions)"
        db_state = "ok"
    except Exception:
        db_label = f"ERROR ({db_path.name})"
        db_state = "crit"

    api_host = os.getenv("API_HOST", "127.0.0.1").strip() or "127.0.0.1"
    api_port = os.getenv("API_PORT", "8000").strip() or "8000"
    api_health_flag = os.getenv("DRONE_ANALYST_ENABLE_API_HEALTH", "auto").strip().lower()
    explicit_target = api_host != "127.0.0.1" or api_port != "8000"

    if not check_api or api_health_flag in {"0", "false", "no", "off"}:
        api_label, api_state = "STANDALONE (Direct DB)", "cyan"
    elif api_health_flag in {"1", "true", "yes", "on"} or explicit_target:
        api_label, api_state = _check_api_endpoint(api_host, api_port, explicit=True)
    elif _is_cloud_standalone_runtime():
        api_label, api_state = "STANDALONE (Direct DB)", "cyan"
    else:
        api_label, api_state = _check_api_endpoint(api_host, api_port, explicit=False)

    provider, configured, _ = get_vlm_provider_status()
    cv_ver = getattr(cv2, "__version__", "unknown")
    if configured:
        pipeline_label = f"CV {cv_ver} + {provider.upper()}"
        pipeline_state = "ok"
    else:
        pipeline_label = f"CV {cv_ver} (Offline)"
        pipeline_state = "ok"

    return SystemHealthStatus(
        api_label=api_label,
        api_state=api_state,
        db_label=db_label,
        db_state=db_state,
        pipeline_label=pipeline_label,
        pipeline_state=pipeline_state,
    )


def severity_badge_html(severity: str) -> str:
    sev = severity.lower()
    cls = {
        "critical": "fb-badge-crit",
        "high": "fb-badge-warn",
        "medium": "fb-badge-cyan",
        "low": "fb-badge-muted",
    }.get(sev, "fb-badge-muted")
    return f'<span class="fb-badge {cls}">{html.escape(sev.upper())}</span>'


def status_badge_html(label: str, state: str = "cyan") -> str:
    cls = {
        "ok": "fb-badge-ok",
        "warn": "fb-badge-warn",
        "crit": "fb-badge-crit",
        "cyan": "fb-badge-cyan",
        "muted": "fb-badge-muted",
    }.get(state, "fb-badge-muted")
    return f'<span class="fb-badge {cls}">{html.escape(label)}</span>'


def render_kpi_card_html(
    label: str,
    value: str | int,
    subtitle: str,
    tone: str = "cyan",
) -> str:
    tone_cls = tone if tone in {"warn", "crit", "ok"} else ""
    return (
        f'<div class="fb-kpi-card {tone_cls}">'
        f'<div class="fb-kpi-label">{html.escape(label)}</div>'
        f'<div class="fb-kpi-value">{html.escape(str(value))}</div>'
        f'<div class="fb-kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def build_telemetry_display_rows(frames: list[FrameRecord]) -> list[dict[str, Any]]:
    """Build operator telemetry rows preserving exact recorded values and honest unavailable fields."""
    rows: list[dict[str, Any]] = []
    for f in frames:
        if f.telemetry is None:
            continue
        t = f.telemetry
        rows.append(
            {
                "timestamp_iso": t.timestamp_iso,
                "frame_id": f.frame_id,
                "drone_id": t.drone_id,
                "zone": t.zone,
                "altitude_m": t.altitude_m,
                "gps": f"{t.lat:.6f}, {t.lon:.6f}",
                "heading_deg": t.heading_deg,
                "flight_status": t.flight_status,
                "sync_delta_s": f.telemetry_delta_sec if f.telemetry_delta_sec is not None else "Unavailable",
                "speed": "Unavailable",
                "battery": "Unavailable",
                "signal": "Unavailable",
            }
        )
    return rows


def get_rules_snapshot() -> dict[str, Any]:
    """Read active YAML security configuration cleanly for the Settings panel."""
    cfg = load_security_config()
    return {
        "restricted_zones": sorted(cfg.restricted_zones),
        "restricted_hours": (
            f"{cfg.restricted_hours_start:02d}:00-{cfg.restricted_hours_end:02d}:00 "
            f"{cfg.restricted_hours_timezone} (enabled={cfg.restricted_hours_enabled})"
        ),
        "loitering_threshold_seconds": cfg.loitering_threshold_seconds,
        "repeated_vehicle_gap_seconds": cfg.repeated_vehicle_reentry_gap_seconds,
        "near_miss_distance_px": cfg.near_miss_distance_px,
        "alert_cooldown_seconds": cfg.alert_cooldown_seconds,
        "spatial_zones": [z.name for z in cfg.spatial_zones],
        "perimeter_lines": [line.name for line in cfg.perimeter_lines],
    }
