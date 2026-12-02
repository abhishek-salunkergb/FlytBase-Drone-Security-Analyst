"""Enterprise Streamlit operations dashboard for the FlytBase Drone Security Analyst."""

from __future__ import annotations

import base64
import html
import io
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from drone_analyst.agent import DroneSecurityAgent
from drone_analyst.config import get_db_path, load_security_config, resolve_project_path
from drone_analyst.dashboard.ui_helpers import (
    CUSTOM_CSS,
    build_telemetry_display_rows,
    compute_session_kpis,
    get_rules_snapshot,
    probe_system_health,
    render_kpi_card_html,
    severity_badge_html,
    status_badge_html,
    sync_streamlit_secrets_to_env,
)
from drone_analyst.indexer import FrameIndexer
from drone_analyst.models import FrameRecord, SecurityAlert, SecurityEvent
from drone_analyst.summarizer import build_session_summary
from drone_analyst.video_processor import (
    DroneVideoProcessor,
    VideoProcessingError,
    default_simulated_scenario,
    save_uploaded_video_safely,
)
from drone_analyst.vlm import UnavailableVLMClient, build_vlm_client, get_vlm_provider_status

NAV_PAGES: list[tuple[str, str]] = [
    ("Security Overview", "Real-time mission summary, live patrol evidence, priority alerts, and telemetry"),
    ("Live Patrol", "Frame-by-frame evidence inspection, object tracks, spatial zones, and patrol ingestion"),
    ("Events & Search", "Full-text FTS5 frame search and chronological security event timeline"),
    ("Alert Center", "Deterministic rule alerts, severity filtering, and linked frame evidence"),
    ("Agent Analyst", "Session-isolated LangChain security analyst Q&A grounded in SQLite records"),
    ("Settings", "Patrol ingestion controls, VLM provider configuration, and active rule diagnostics"),
]
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_SEED_LOCK = threading.Lock()


def ensure_demo_data_initialized(
    indexer: FrameIndexer,
    processor: DroneVideoProcessor,
) -> bool:
    """Seed bundled simulated and demo video sessions once when the database is empty."""
    auto_seed = os.getenv("DRONE_ANALYST_AUTO_SEED", "true").strip().lower()
    if auto_seed in {"0", "false", "no", "off"}:
        return False

    with _SEED_LOCK:
        if indexer.list_sessions():
            return False
        processor.process_simulated_frames(
            default_simulated_scenario(),
            session_id="demo-sim-patrol",
        )
        demo_path = resolve_project_path("datasets/demo/patrol_demo.mp4")
        if demo_path.exists() and demo_path.is_file():
            processor.process_video(
                demo_path,
                session_id="demo-vid-patrol",
                sample_every_n_frames=10,
                max_frames=18,
                enable_vlm=False,
            )
        return True


@st.cache_resource
def _get_services_for_db(db_path_str: str) -> tuple[FrameIndexer, DroneVideoProcessor, DroneSecurityAgent]:
    indexer = FrameIndexer(db_path_str)
    cfg = load_security_config()
    processor = DroneVideoProcessor(indexer=indexer, rules_config=cfg)
    agent = DroneSecurityAgent(indexer=indexer, timezone=cfg.restricted_hours_timezone)
    return indexer, processor, agent


def get_services() -> tuple[FrameIndexer, DroneVideoProcessor, DroneSecurityAgent]:
    return _get_services_for_db(str(get_db_path()))


def _resolve_dashboard_vlm(enable_vlm: bool, selected_provider: str):
    """Return `(vlm_client, is_live_ready, status_message)` without fabricating availability."""
    if not enable_vlm:
        return UnavailableVLMClient("Live VLM disabled in dashboard"), False, "VLM disabled (CV-only mode)"
    norm, configured, reason = get_vlm_provider_status(selected_provider)
    if not configured:
        return UnavailableVLMClient(reason), False, f"VLM unavailable ({norm}): {reason}"
    return build_vlm_client(provider=norm), True, f"Live VLM ready ({norm})"


def _decode_thumbnail_with_optional_overlay(
    thumbnail_b64: str,
    show_zone_overlay: bool,
) -> Image.Image:
    raw = base64.b64decode(thumbnail_b64)
    if not show_zone_overlay:
        return Image.open(io.BytesIO(raw))

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return Image.open(io.BytesIO(raw))

    cfg = load_security_config()
    h, w = img.shape[:2]
    # Overlay spatial geometry scaled to the stored thumbnail using the 640x360 patrol canvas
    sx, sy = w / 640.0, h / 360.0
    for z in cfg.spatial_zones:
        if len(z.points) >= 3:
            pts = np.array([[int(px * sx), int(py * sy)] for px, py in z.points], dtype=np.int32)
            cv2.polylines(img, [pts], isClosed=True, color=(34, 211, 238), thickness=1)
            cv2.putText(
                img,
                z.name,
                (int(pts[0][0]) + 3, max(12, int(pts[0][1]) + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (34, 211, 238),
                1,
            )
    for line in cfg.perimeter_lines:
        p1 = (int(line.start[0] * sx), int(line.start[1] * sy))
        p2 = (int(line.end[0] * sx), int(line.end[1] * sy))
        cv2.line(img, p1, p2, (245, 158, 11), 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _render_sidebar(indexer: FrameIndexer) -> str:
    with st.sidebar:
        st.markdown(
            '<div class="fb-brand">'
            '<div class="fb-brand-title">FLYTBASE</div>'
            '<div class="fb-brand-sub">DRONE SECURITY OPERATIONS</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        page_names = [name for name, _ in NAV_PAGES]
        if st.session_state.get("nav_page_radio") not in page_names:
            st.session_state["nav_page_radio"] = page_names[0]
        selected_page = st.radio(
            "Navigation",
            page_names,
            key="nav_page_radio",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected_page

        st.divider()
        st.caption("SYSTEM HEALTH")
        health = probe_system_health(indexer, check_api=True)
        st.markdown(
            '<div class="fb-panel">'
            f'<div class="fb-health-row"><span class="fb-health-label">API Service</span>'
            f"{status_badge_html(health.api_label, health.api_state)}</div>"
            f'<div class="fb-health-row"><span class="fb-health-label">Database</span>'
            f"{status_badge_html(health.db_label, health.db_state)}</div>"
            f'<div class="fb-health-row"><span class="fb-health-label">Video Pipeline</span>'
            f"{status_badge_html(health.pipeline_label, health.pipeline_state)}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    return selected_page


def _render_header(
    page_title: str,
    page_desc: str,
    sessions: list[dict[str, Any]],
    indexer: FrameIndexer,
) -> str | None:
    top_left, top_mid, top_right = st.columns([3.0, 2.2, 0.8])
    with top_left:
        st.title(page_title)
        st.caption(page_desc)

    session_map = {s["session_id"]: s for s in sessions}
    session_ids = [s["session_id"] for s in sessions]
    selected_sid: str | None = None

    with top_mid:
        if session_ids:
            selector_key = "active_session_selector"
            current_sid = st.session_state.get("active_session")
            if st.session_state.get(selector_key) not in session_ids:
                st.session_state[selector_key] = (
                    current_sid if current_sid in session_ids else session_ids[0]
                )
            selected_sid = st.selectbox(
                "Active Patrol Session",
                session_ids,
                key=selector_key,
                format_func=lambda sid: (
                    f"{sid} · {session_map[sid]['source_type']} "
                    f"({session_map[sid]['total_frames']} frames)"
                ),
            )
            if st.session_state.get("_last_rendered_session") != selected_sid:
                st.session_state["inspected_alert_id"] = None
                st.session_state["selected_frame_id"] = None
                st.session_state["_last_rendered_session"] = selected_sid
            st.session_state["active_session"] = selected_sid
        else:
            st.selectbox("Active Patrol Session", ["No indexed sessions"], disabled=True)

    with top_right:
        st.write("")
        if st.button("Refresh", width="stretch"):
            st.rerun()

    if selected_sid:
        sess = session_map[selected_sid]
        stats = indexer.get_session_stats(selected_sid)
        patrol_status = str(sess.get("status", "unknown")).upper()
        st_tone = "ok" if patrol_status == "COMPLETED" else ("crit" if patrol_status == "FAILED" else "warn")
        ts_window = (
            f"{stats['min_timestamp_iso']} → {stats['max_timestamp_iso']}"
            if stats.get("min_timestamp_iso")
            else "No frame timestamps recorded"
        )
        st.markdown(
            f'<div class="fb-panel" style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;justify-content:space-between;">'
            f'<div>{status_badge_html(patrol_status, st_tone)} '
            f'{status_badge_html(str(sess.get("source_type", "")).upper(), "cyan")} '
            f'<span class="fb-meta">Session: <code>{html.escape(selected_sid)}</code> · '
            f'Source: <b>{html.escape(str(sess.get("source_name", "")))}</b></span></div>'
            f'<div class="fb-meta">Window: <code>{html.escape(ts_window)}</code></div>'
            "</div>",
            unsafe_allow_html=True,
        )
    return selected_sid


def _render_kpi_strip(
    frames: list[FrameRecord],
    events: list[SecurityEvent],
    alerts: list[SecurityAlert],
) -> None:
    kpis = compute_session_kpis(frames, events, alerts)
    alert_tone = "crit" if kpis.critical_alerts > 0 else ("warn" if kpis.open_alerts > 0 else "ok")
    tel_tone = "ok" if kpis.telemetry_coverage_pct >= 90.0 else ("warn" if kpis.telemetry_samples > 0 else "crit")
    tel_sub = (
        f"{kpis.telemetry_samples}/{kpis.total_frames} frames synced"
        + (f" · max Δ {kpis.max_telemetry_delta_sec:.2f}s" if kpis.max_telemetry_delta_sec is not None else "")
        if kpis.telemetry_samples > 0
        else "No telemetry samples linked"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        render_kpi_card_html(
            "Active Tracks",
            kpis.active_tracks,
            f"{kpis.confirmed_track_obs} confirmed · {kpis.probable_match_obs} probable obs",
            tone="cyan",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        render_kpi_card_html(
            "Events Detected",
            kpis.events_detected,
            f"{kpis.transition_events} spatial transitions logged",
            tone="cyan",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        render_kpi_card_html(
            "Open Alerts",
            kpis.open_alerts,
            f"{kpis.critical_alerts} critical · {kpis.high_alerts} high",
            tone=alert_tone,
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        render_kpi_card_html(
            "Telemetry Health",
            f"{kpis.telemetry_coverage_pct:.0f}%" if kpis.total_frames else "Unavailable",
            tel_sub,
            tone=tel_tone,
        ),
        unsafe_allow_html=True,
    )


def _render_live_patrol_evidence(
    frames: list[FrameRecord],
    key_prefix: str = "ev",
) -> FrameRecord | None:
    st.subheader("Live Patrol Evidence")
    if not frames:
        st.info("No frames indexed for this patrol session.")
        return None

    frame_ids = [f.frame_id for f in frames]
    selected_fid = st.session_state.get("selected_frame_id")
    current_idx = frame_ids.index(selected_fid) if selected_fid in frame_ids else 0
    slider_key = f"{key_prefix}_slider_{frames[0].session_id}"
    sync_key = f"{slider_key}_synced_fid"

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([0.8, 0.8, 3.0, 1.4])
    if ctrl1.button("Prev", key=f"{key_prefix}_prev", width="stretch", disabled=current_idx <= 0):
        current_idx -= 1
        st.session_state["selected_frame_id"] = frame_ids[current_idx]
        st.session_state[slider_key] = current_idx
        st.session_state[sync_key] = frame_ids[current_idx]
        st.rerun()
    if ctrl2.button("Next", key=f"{key_prefix}_next", width="stretch", disabled=current_idx >= len(frames) - 1):
        current_idx += 1
        st.session_state["selected_frame_id"] = frame_ids[current_idx]
        st.session_state[slider_key] = current_idx
        st.session_state[sync_key] = frame_ids[current_idx]
        st.rerun()

    if len(frames) > 1:
        if slider_key not in st.session_state or (
            selected_fid in frame_ids and selected_fid != st.session_state.get(sync_key)
        ):
            st.session_state[slider_key] = current_idx
            st.session_state[sync_key] = frame_ids[current_idx]
        slider_idx = ctrl3.slider(
            "Frame Timeline",
            min_value=0,
            max_value=len(frames) - 1,
            format="Frame %d",
            key=slider_key,
            label_visibility="collapsed",
        )
        if slider_idx != current_idx:
            current_idx = slider_idx
            st.session_state["selected_frame_id"] = frame_ids[current_idx]
            st.session_state[sync_key] = frame_ids[current_idx]
            st.rerun()
    else:
        ctrl3.caption("Single frame indexed in this session.")

    show_overlay = ctrl4.checkbox("Zone Overlay", value=False, key=f"{key_prefix}_overlay")

    frame = frames[current_idx]
    st.session_state["selected_frame_id"] = frame.frame_id

    if frame.vlm_status == "ok":
        inf_badge = status_badge_html("LIVE VLM", "ok")
    elif frame.vlm_status == "simulated":
        inf_badge = status_badge_html("SIMULATED", "cyan")
    else:
        inf_badge = status_badge_html(f"CV-ONLY ({frame.vlm_status.upper()})", "warn")

    st.markdown(
        f'<div class="fb-panel">'
        f"{inf_badge} "
        f"{status_badge_html(f'ZONE: {frame.zone}', 'cyan')} "
        f'<span class="fb-meta">Frame <b>#{frame.frame_number}</b> · '
        f'<code>{html.escape(frame.timestamp_iso)}</code></span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if frame.thumbnail_b64:
        img = _decode_thumbnail_with_optional_overlay(frame.thumbnail_b64, show_zone_overlay=show_overlay)
        caption = f"{frame.frame_id} · {frame.zone} · {frame.timestamp_iso}"
        if show_overlay:
            caption += " · Reference 640x360 spatial overlay"
        st.image(img, caption=caption, width="stretch")
    else:
        st.markdown(
            '<div class="fb-panel">'
            '<div class="fb-meta">SIMULATED PATROL EVIDENCE (NO VIDEO RASTER)</div>'
            f'<div style="margin-top:0.4rem;">{html.escape(frame.description)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.write(f"**Frame Description:** {frame.description}")
    if frame.vlm_error:
        st.caption(f"VLM Status Detail: {frame.vlm_error}")

    if frame.detected_objects:
        obj_rows = [
            {
                "Track ID": f"#{o.track_id}" if o.track_id is not None else "—",
                "Class": o.class_name,
                "Label": o.descriptor or o.class_name,
                "Confidence": round(o.confidence, 3),
                "Match Type": o.match_type,
                "Entity ID": o.probable_match_id or "—",
                "BBox": str([round(v, 1) for v in o.bbox]) if o.bbox else "Unavailable",
            }
            for o in frame.detected_objects
        ]
        st.dataframe(pd.DataFrame(obj_rows), width="stretch", hide_index=True)
    else:
        st.caption("No detected objects recorded on this frame.")

    return frame


def _render_alert_inspector(
    alert: SecurityAlert,
    frames_by_id: dict[str, FrameRecord],
) -> None:
    st.markdown(
        f'<div class="fb-panel">'
        f"{severity_badge_html(alert.severity)} "
        f"<b>{html.escape(alert.title)}</b><br/>"
        f'<span class="fb-meta">Rule: <code>{html.escape(alert.rule_name)}</code> · '
        f'Zone: <code>{html.escape(alert.zone)}</code> · '
        f'Time: <code>{html.escape(alert.timestamp_iso)}</code> · '
        f'ID: <code>{html.escape(alert.alert_id)}</code></span>'
        f'<div style="margin-top:0.5rem;">{html.escape(alert.description)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.json(alert.evidence)
    if alert.frame_ids:
        linked = [frames_by_id[fid] for fid in alert.frame_ids if fid in frames_by_id]
        if linked:
            st.caption(f"Linked Evidence Frames ({len(linked)}):")
            for lf in linked:
                st.markdown(f"- **{lf.frame_id}** (`{lf.timestamp_iso}`, `{lf.zone}`): {lf.description}")
                if lf.thumbnail_b64:
                    st.image(
                        base64.b64decode(lf.thumbnail_b64),
                        caption=f"{lf.frame_id} · {lf.zone}",
                        width=320,
                    )
        else:
            st.caption(f"Referenced frame IDs: {', '.join(alert.frame_ids)}")


def _render_priority_alerts(
    alerts: list[SecurityAlert],
    frames: list[FrameRecord],
    key_prefix: str = "ov",
    max_items: int | None = 6,
) -> None:
    st.subheader("Priority Alerts")
    if not alerts:
        st.success("No deterministic security alerts triggered in this session.")
        return

    ordered = sorted(
        alerts,
        key=lambda a: (_SEVERITY_RANK.get(a.severity.lower(), 99), a.timestamp),
    )
    displayed = ordered[:max_items] if max_items else ordered
    frames_by_id = {f.frame_id: f for f in frames}

    for alt in displayed:
        col_info, col_btn = st.columns([4.2, 1.1])
        with col_info:
            fref = alt.frame_ids[0] if alt.frame_ids else "—"
            st.markdown(
                f'<div class="fb-alert-card {html.escape(alt.severity.lower())}">'
                f"{severity_badge_html(alt.severity)} "
                f"<b>{html.escape(alt.title)}</b>"
                f'<div class="fb-meta" style="margin-top:0.3rem;">'
                f"Zone: <code>{html.escape(alt.zone)}</code> · "
                f"<code>{html.escape(alt.timestamp_iso)}</code> · "
                f"Ref: <code>{html.escape(fref)}</code>"
                "</div></div>",
                unsafe_allow_html=True,
            )
        with col_btn:
            if st.button("Inspect", key=f"{key_prefix}_inspect_{alt.alert_id}", width="stretch"):
                st.session_state["inspected_alert_id"] = alt.alert_id
                if alt.frame_ids and alt.frame_ids[0] in frames_by_id:
                    st.session_state["selected_frame_id"] = alt.frame_ids[0]
                st.rerun()

    inspected_id = st.session_state.get("inspected_alert_id")
    selected_alert = next((a for a in alerts if a.alert_id == inspected_id), None)
    if selected_alert is not None:
        with st.expander(f"Inspected Alert Evidence — {selected_alert.alert_id}", expanded=True):
            _render_alert_inspector(selected_alert, frames_by_id)


def _render_event_timeline(
    events: list[SecurityEvent],
    key_prefix: str = "tl",
    compact: bool = False,
) -> None:
    st.subheader("Event Timeline")
    if not events:
        st.info("No security events recorded for this session.")
        return

    event_types = sorted({e.event_type for e in events})
    severities = sorted({e.severity for e in events})
    fc1, fc2 = st.columns(2)
    sel_type = fc1.selectbox("Event Type", ["All", *event_types], key=f"{key_prefix}_type")
    sel_sev = fc2.selectbox("Severity", ["All", *severities], key=f"{key_prefix}_sev")

    filtered = [
        e
        for e in events
        if (sel_type == "All" or e.event_type == sel_type)
        and (sel_sev == "All" or e.severity == sel_sev)
    ]
    if not filtered:
        st.info("No events match the selected filters.")
        return

    rows = [
        {
            "Timestamp": e.timestamp_iso,
            "Event Type": e.event_type,
            "Track ID": f"#{e.track_id}" if e.track_id is not None else "—",
            "Zone": e.zone,
            "Severity": e.severity.upper(),
            "Object": e.class_name or "—",
            "Details": e.message,
        }
        for e in (filtered[:40] if compact else filtered)
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if compact and len(filtered) > 40:
        st.caption(f"Showing first 40 of {len(filtered)} chronological events. Open Events & Search for the full log.")


def _render_telemetry_panel(
    frames: list[FrameRecord],
    selected_frame: FrameRecord | None = None,
    show_table: bool = True,
) -> None:
    st.subheader("Drone Telemetry")
    tel_rows = build_telemetry_display_rows(frames)
    if not tel_rows:
        st.warning("Telemetry unavailable: no synchronized telemetry samples exist for this session.")
        return

    active_tel = (
        selected_frame.telemetry
        if selected_frame is not None and selected_frame.telemetry is not None
        else next((f.telemetry for f in reversed(frames) if f.telemetry is not None), None)
    )
    active_delta = (
        selected_frame.telemetry_delta_sec
        if selected_frame is not None and selected_frame.telemetry is not None
        else next((f.telemetry_delta_sec for f in reversed(frames) if f.telemetry is not None), None)
    )

    if active_tel is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Drone ID", active_tel.drone_id)
        m2.metric("Altitude", f"{active_tel.altitude_m} m")
        m3.metric("Flight Status", active_tel.flight_status)

        m4, m5, m6 = st.columns(3)
        m4.metric("GPS Coordinates", f"{active_tel.lat:.5f}, {active_tel.lon:.5f}")
        m5.metric("Speed / Battery", "Unavailable")
        m6.metric(
            "Signal / Sync Δ",
            f"Unavailable / {active_delta:.2f}s" if active_delta is not None else "Unavailable",
        )
        st.caption(
            f"Active telemetry zone: `{active_tel.zone}` · Heading: `{active_tel.heading_deg}°`. "
            "Speed, battery, and RF signal are not present in `TelemetryRecord` and are shown as Unavailable."
        )

    if show_table:
        st.dataframe(pd.DataFrame(tel_rows), width="stretch", hide_index=True)


def _render_agent_panel(
    agent: DroneSecurityAgent,
    active_session: str,
    key_prefix: str = "agent",
) -> None:
    st.subheader("AI Security Analyst")
    st.caption(
        f"Grounded Q&A strictly scoped to session `{active_session}` using SQLite-backed LangChain tools."
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    preset: str | None = None
    if p1.button("Vehicles today", key=f"{key_prefix}_p1", width="stretch"):
        preset = "What vehicles entered today?"
    if p2.button("Blue truck repeat?", key=f"{key_prefix}_p2", width="stretch"):
        preset = "Was the blue truck detected more than once?"
    if p3.button("People detected?", key=f"{key_prefix}_p3", width="stretch"):
        preset = "Were any people detected?"
    if p4.button("Near gate events", key=f"{key_prefix}_p4", width="stretch"):
        preset = "What happened near the gate?"
    if p5.button("Session summary", key=f"{key_prefix}_p5", width="stretch"):
        preset = "Summarize today's security activity."

    chat_key = f"chat_history_{active_session}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    if not st.session_state[chat_key]:
        st.info(
            "Ask a question or choose a quick analyst query above to inspect indexed frames, "
            "vehicle history, alerts, or telemetry for this session."
        )

    for role, content in st.session_state[chat_key]:
        with st.chat_message(role):
            st.markdown(content)

    user_q = st.chat_input("Ask about vehicles, people, zones, timestamps, or alerts...") or preset
    if user_q:
        st.session_state[chat_key].append(("user", user_q))
        try:
            with st.spinner("Querying indexed session records..."):
                resp = agent.ask(user_q, session_id=active_session, conversation_id=active_session)
            meta = (
                f"`session={resp.session_id}` · `mode={resp.mode}` · "
                f"`tools={resp.tools_called}` · `records={resp.raw_records_count}`"
            )
            bot_msg = f"{resp.answer}\n\n{meta}"
            if resp.error:
                bot_msg += f"\n\n`provider_notice={resp.error}`"
        except Exception as exc:
            bot_msg = f"Analyst execution failed: `{exc}`"
        st.session_state[chat_key].append(("assistant", bot_msg))
        st.rerun()


def _render_ingestion_controls(
    processor: DroneVideoProcessor,
    key_prefix: str = "ing",
) -> None:
    c1, c2 = st.columns(2)
    with c1:
        uploaded = st.file_uploader(
            "Upload drone video (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            key=f"{key_prefix}_uploader",
        )
        sample_every = st.number_input(
            "Sample every N frames",
            min_value=1,
            max_value=120,
            value=10,
            key=f"{key_prefix}_sample",
        )
        max_frames = st.number_input(
            "Max sampled frames (0 = all)",
            min_value=0,
            max_value=500,
            value=25,
            key=f"{key_prefix}_max_frames",
        )

    with c2:
        env_provider = os.getenv("VLM_PROVIDER", "none").strip().lower()
        provider_options = ["none", "gemini", "openai"]
        default_provider_idx = provider_options.index(env_provider) if env_provider in provider_options else 0
        enable_vlm = st.checkbox("Enable live VLM", value=False, key=f"{key_prefix}_enable_vlm")
        selected_provider = st.selectbox(
            "VLM Provider",
            provider_options,
            index=default_provider_idx,
            disabled=not enable_vlm,
            key=f"{key_prefix}_vlm_provider",
        )
        vlm_client, vlm_ready, vlm_status_msg = _resolve_dashboard_vlm(enable_vlm, selected_provider)
        if enable_vlm and not vlm_ready:
            st.warning(vlm_status_msg)
        elif enable_vlm and vlm_ready:
            st.info(vlm_status_msg)
        else:
            st.caption(vlm_status_msg)

    b1, b2, b3 = st.columns(3)
    if b1.button(
        "Process Uploaded Video",
        disabled=uploaded is None,
        key=f"{key_prefix}_btn_upload",
        width="stretch",
    ):
        assert uploaded is not None
        tmp_path: Path | None = None
        try:
            with st.spinner("Processing uploaded video..."):
                tmp_path = save_uploaded_video_safely(uploaded.name, uploaded.getvalue())
                report = processor.process_video(
                    tmp_path,
                    sample_every_n_frames=int(sample_every),
                    max_frames=int(max_frames) or None,
                    enable_vlm=enable_vlm,
                    vlm_client=vlm_client,
                )
            st.session_state["active_session"] = report.session_id
            st.session_state["active_session_selector"] = report.session_id
            st.session_state["selected_frame_id"] = None
            st.session_state["inspected_alert_id"] = None
            st.success(
                f"Processed {report.frames_processed} frames "
                f"(vlm_ok={report.vlm_ok_frames}, vlm_unavailable={report.vlm_unavailable_frames})"
            )
            st.rerun()
        except VideoProcessingError as exc:
            st.error(str(exc))
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    if b2.button(
        "Run Bundled Demo Video (patrol_demo.mp4)",
        key=f"{key_prefix}_btn_demo",
        width="stretch",
    ):
        demo_path = resolve_project_path("datasets/demo/patrol_demo.mp4")
        try:
            with st.spinner("Processing patrol_demo.mp4..."):
                report = processor.process_video(
                    demo_path,
                    sample_every_n_frames=int(sample_every),
                    max_frames=int(max_frames) or None,
                    enable_vlm=enable_vlm,
                    vlm_client=vlm_client,
                )
            st.session_state["active_session"] = report.session_id
            st.session_state["active_session_selector"] = report.session_id
            st.session_state["selected_frame_id"] = None
            st.session_state["inspected_alert_id"] = None
            st.success(
                f"Demo video indexed: {report.frames_processed} frames, {report.alerts_count} alerts "
                f"(vlm_ok={report.vlm_ok_frames}, vlm_unavailable={report.vlm_unavailable_frames})"
            )
            st.rerun()
        except VideoProcessingError as exc:
            st.error(str(exc))

    if b3.button(
        "Run Simulated Patrol Scenario",
        key=f"{key_prefix}_btn_sim",
        width="stretch",
    ):
        with st.spinner("Indexing simulated patrol scenario..."):
            report = processor.process_simulated_frames(default_simulated_scenario())
        st.session_state["active_session"] = report.session_id
        st.session_state["active_session_selector"] = report.session_id
        st.session_state["selected_frame_id"] = None
        st.session_state["inspected_alert_id"] = None
        st.success(f"Simulated patrol indexed: {report.frames_processed} frames, {report.alerts_count} alerts")
        st.rerun()


def render_dashboard() -> None:
    st.set_page_config(
        page_title="FlytBase Drone Security Analyst",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    sync_streamlit_secrets_to_env()
    indexer, processor, agent = get_services()
    ensure_demo_data_initialized(indexer, processor)
    active_page = _render_sidebar(indexer)
    page_desc = dict(NAV_PAGES).get(active_page, "")
    sessions = indexer.list_sessions()
    active_session = _render_header(active_page, page_desc, sessions, indexer)

    if not active_session:
        st.info(
            "No patrol sessions indexed yet. Run the bundled synthetic demo video, simulate a patrol, or upload a video below."
        )
        _render_ingestion_controls(processor, key_prefix="empty")
        return

    frames = indexer.search_frames(session_id=active_session, limit=5000)
    events = indexer.search_events(session_id=active_session, limit=5000)
    alerts = indexer.get_alerts(session_id=active_session, limit=5000)
    summary = build_session_summary(indexer, active_session)

    if active_page == "Security Overview":
        _render_kpi_strip(frames, events, alerts)
        st.markdown(
            f'<div class="fb-panel" style="margin-top:0.75rem;">'
            f'<div class="fb-meta">GROUNDED SESSION SUMMARY</div>'
            f'<div style="margin-top:0.35rem;font-weight:600;">{html.escape(summary.one_sentence)}</div>'
            f'<div class="fb-meta" style="margin-top:0.35rem;">{html.escape(summary.one_paragraph)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        left_col, right_col = st.columns([1.35, 1.0])
        with left_col:
            selected_frame = _render_live_patrol_evidence(frames, key_prefix="ov_ev")
        with right_col:
            _render_priority_alerts(alerts, frames, key_prefix="ov", max_items=6)

        st.divider()
        bot_left, bot_right = st.columns([1.25, 1.0])
        with bot_left:
            _render_event_timeline(events, key_prefix="ov_tl", compact=True)
        with bot_right:
            _render_telemetry_panel(frames, selected_frame=selected_frame, show_table=False)

    elif active_page == "Live Patrol":
        _render_kpi_strip(frames, events, alerts)
        st.write("")
        left_col, right_col = st.columns([1.45, 1.0])
        with left_col:
            selected_frame = _render_live_patrol_evidence(frames, key_prefix="lp_ev")
        with right_col:
            _render_telemetry_panel(frames, selected_frame=selected_frame, show_table=True)

        with st.expander("Ingest New Video or Simulated Patrol", expanded=False):
            _render_ingestion_controls(processor, key_prefix="lp")

    elif active_page == "Events & Search":
        st.subheader("Indexed Frame Search (SQLite FTS5 + Relational Filters)")
        sc1, sc2, sc3, sc4 = st.columns(4)
        q_text = sc1.text_input("FTS5 description query", placeholder="e.g. blue truck")
        q_obj = sc2.text_input("Object filter", placeholder="e.g. person, truck")
        q_zone = sc3.text_input("Zone filter", placeholder="e.g. main_gate")
        q_evt = sc4.text_input("Event type filter", placeholder="e.g. dwell, zone_enter")

        matched = indexer.search_frames(
            query=q_text or None,
            obj=q_obj or None,
            zone=q_zone or None,
            event_type=q_evt or None,
            session_id=active_session,
            limit=200,
        )
        st.write(f"Found **{len(matched)}** matching frame(s) in `{active_session}`.")
        if matched:
            m_rows = [
                {
                    "Frame ID": f.frame_id,
                    "Timestamp": f.timestamp_iso,
                    "Zone": f.zone,
                    "Status": f.vlm_status,
                    "Objects": ", ".join(
                        f"{o.descriptor or o.class_name} [{o.match_type}]" for o in f.detected_objects
                    )
                    or "none",
                    "Description": f.description,
                }
                for f in matched
            ]
            st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)
        else:
            st.info("No indexed frames matched those search criteria.")

        st.divider()
        _render_event_timeline(events, key_prefix="es_tl", compact=False)

    elif active_page == "Alert Center":
        _render_kpi_strip(frames, events, alerts)
        st.write("")
        f1, f2 = st.columns(2)
        sev_opts = ["All", "critical", "high", "medium", "low"]
        rule_opts = ["All", *sorted({a.rule_name for a in alerts})]
        sel_sev = f1.selectbox("Filter Severity", sev_opts, key="ac_sev")
        sel_rule = f2.selectbox("Filter Rule", rule_opts, key="ac_rule")

        filtered_alerts = indexer.get_alerts(
            session_id=active_session,
            severity=None if sel_sev == "All" else sel_sev,
            rule_name=None if sel_rule == "All" else sel_rule,
            limit=500,
        )
        _render_priority_alerts(filtered_alerts, frames, key_prefix="ac", max_items=None)

    elif active_page == "Agent Analyst":
        _render_agent_panel(agent, active_session=active_session, key_prefix="aa")

    elif active_page == "Settings":
        st.subheader("Patrol Ingestion & VLM Configuration")
        _render_ingestion_controls(processor, key_prefix="set")

        st.divider()
        c_rules, c_env = st.columns(2)
        with c_rules:
            st.subheader("Active Security Rules (`configs/security_rules.yaml`)")
            st.json(get_rules_snapshot())
        with c_env:
            st.subheader("Runtime Environment Status")
            llm_provider = os.getenv("LLM_PROVIDER", "none").strip().lower() or "none"
            has_llm_key = bool(
                os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")
            )
            st.json(
                {
                    "database_path": str(get_db_path()),
                    "vlm_provider_env": os.getenv("VLM_PROVIDER", "none"),
                    "llm_provider_env": llm_provider,
                    "api_key_present": has_llm_key,
                    "agent_mode": (
                        "langchain_llm (when invoked)"
                        if agent.chat_model is not None
                        else "deterministic_tool_fallback (offline)"
                    ),
                }
            )


if __name__ == "__main__":
    render_dashboard()
