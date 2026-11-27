"""Streamlit dashboard for the FlytBase Drone Security Analyst Agent."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from drone_analyst.agent import DroneSecurityAgent
from drone_analyst.config import get_db_path, load_security_config, resolve_project_path
from drone_analyst.indexer import FrameIndexer
from drone_analyst.summarizer import build_session_summary
from drone_analyst.video_processor import (
    DroneVideoProcessor,
    VideoProcessingError,
    default_simulated_scenario,
    save_uploaded_video_safely,
)
from drone_analyst.vlm import UnavailableVLMClient, build_vlm_client, get_vlm_provider_status


@st.cache_resource
def get_services() -> tuple[FrameIndexer, DroneVideoProcessor, DroneSecurityAgent]:
    indexer = FrameIndexer(get_db_path())
    cfg = load_security_config()
    processor = DroneVideoProcessor(indexer=indexer, rules_config=cfg)
    agent = DroneSecurityAgent(indexer=indexer, timezone=cfg.restricted_hours_timezone)
    return indexer, processor, agent


def _resolve_dashboard_vlm(enable_vlm: bool, selected_provider: str):
    """Return `(vlm_client, is_live_ready, status_message)` without fabricating availability."""
    if not enable_vlm:
        return UnavailableVLMClient("Live VLM disabled in dashboard"), False, "VLM disabled (CV-only mode)"
    norm, configured, reason = get_vlm_provider_status(selected_provider)
    if not configured:
        return UnavailableVLMClient(reason), False, f"VLM unavailable ({norm}): {reason}"
    return build_vlm_client(provider=norm), True, f"Live VLM ready ({norm})"


def render_dashboard() -> None:
    st.set_page_config(page_title="FlytBase Drone Security Analyst", layout="wide")
    indexer, processor, agent = get_services()

    st.title("FlytBase Drone Security Analyst")
    st.caption(
        "OpenCV frame processing · Simulated fallback · Telemetry association · SQLite FTS5 · Deterministic alerts · LangChain agent"
    )

    with st.sidebar:
        st.header("1. Ingest Patrol Data")
        uploaded = st.file_uploader("Upload drone video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        sample_every = st.number_input("Sample every N frames", min_value=1, max_value=120, value=10)
        max_frames = st.number_input("Max sampled frames (0 = all)", min_value=0, max_value=500, value=25)

        env_provider = os.getenv("VLM_PROVIDER", "none").strip().lower()
        provider_options = ["none", "gemini", "openai"]
        default_provider_idx = provider_options.index(env_provider) if env_provider in provider_options else 0
        enable_vlm = st.checkbox("Enable live VLM", value=False)
        selected_provider = st.selectbox(
            "VLM Provider",
            provider_options,
            index=default_provider_idx,
            disabled=not enable_vlm,
        )
        vlm_client, vlm_ready, vlm_status_msg = _resolve_dashboard_vlm(enable_vlm, selected_provider)
        if enable_vlm and not vlm_ready:
            st.warning(vlm_status_msg)
        elif enable_vlm and vlm_ready:
            st.info(vlm_status_msg)
        else:
            st.caption(vlm_status_msg)

        if st.button("Process Uploaded Video", disabled=uploaded is None, width="stretch"):
            assert uploaded is not None
            tmp_path: Path | None = None
            try:
                tmp_path = save_uploaded_video_safely(uploaded.name, uploaded.getvalue())
                report = processor.process_video(
                    tmp_path,
                    sample_every_n_frames=int(sample_every),
                    max_frames=int(max_frames) or None,
                    enable_vlm=enable_vlm,
                    vlm_client=vlm_client,
                )
                st.session_state["active_session"] = report.session_id
                st.success(
                    f"Processed {report.frames_processed} frames "
                    f"(vlm_ok={report.vlm_ok_frames}, vlm_unavailable={report.vlm_unavailable_frames})"
                )
            except VideoProcessingError as exc:
                st.error(str(exc))
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

        if st.button("Run Bundled Demo Video (patrol_demo.mp4)", width="stretch"):
            demo_path = resolve_project_path("datasets/demo/patrol_demo.mp4")
            try:
                report = processor.process_video(
                    demo_path,
                    sample_every_n_frames=int(sample_every),
                    max_frames=int(max_frames) or None,
                    enable_vlm=enable_vlm,
                    vlm_client=vlm_client,
                )
                st.session_state["active_session"] = report.session_id
                st.success(
                    f"Demo video indexed: {report.frames_processed} frames, {report.alerts_count} alerts "
                    f"(vlm_ok={report.vlm_ok_frames}, vlm_unavailable={report.vlm_unavailable_frames})"
                )
            except VideoProcessingError as exc:
                st.error(str(exc))

        if st.button("Run Simulated Patrol Scenario", width="stretch"):
            report = processor.process_simulated_frames(default_simulated_scenario())
            st.session_state["active_session"] = report.session_id
            st.success(f"Simulated patrol indexed: {report.frames_processed} frames, {report.alerts_count} alerts")

        sessions = indexer.list_sessions()
        session_ids = [s["session_id"] for s in sessions]
        if session_ids:
            default_idx = 0
            if st.session_state.get("active_session") in session_ids:
                default_idx = session_ids.index(st.session_state["active_session"])
            active_session = st.selectbox("Active Session", session_ids, index=default_idx)
            st.session_state["active_session"] = active_session
        else:
            active_session = None

    if not active_session:
        st.info(
            "No patrol sessions indexed yet. Use the sidebar to run the bundled demo video, simulate a patrol, or upload a video."
        )
        st.stop()

    summary = build_session_summary(indexer, active_session)
    stats = summary.stats

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Frames", stats["frames"])
    c2.metric("Logged Events", stats["events"])
    c3.metric("Security Alerts", stats["alerts"])
    c4.metric("Zones Covered", len(stats["zones"]))

    st.subheader("Session Summary")
    st.info(summary.one_sentence)
    st.write(summary.one_paragraph)

    tab_alerts, tab_frames, tab_search, tab_telemetry, tab_events, tab_agent = st.tabs(
        ["Security Alerts", "Frame Descriptions", "Indexed Search", "Telemetry", "Detected Events", "Agent Chat"]
    )

    with tab_alerts:
        alerts = indexer.get_alerts(session_id=active_session)
        if not alerts:
            st.write("No deterministic security alerts triggered in this session.")
        else:
            for alt in alerts:
                with st.expander(f"[{alt.severity.upper()}] {alt.title} — {alt.timestamp_iso}", expanded=True):
                    st.write(alt.description)
                    st.json(alt.evidence)

    with tab_frames:
        frames = indexer.search_frames(session_id=active_session, limit=200)
        rows = [
            {
                "frame_number": f.frame_number,
                "timestamp_iso": f.timestamp_iso,
                "zone": f.zone,
                "inference_mode": (
                    "LIVE VLM"
                    if f.vlm_status == "ok"
                    else ("SIMULATED" if f.vlm_status == "simulated" else f"CV-ONLY ({f.vlm_status})")
                ),
                "description": f.description,
                "objects": ", ".join(
                    f"{o.descriptor or o.class_name} [{o.match_type}:{o.probable_match_id}]"
                    for o in f.detected_objects
                )
                or "none",
            }
            for f in frames
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch")

        thumb_frames = [f for f in frames if f.thumbnail_b64]
        if thumb_frames:
            st.subheader("Sampled Frame Previews")
            cols = st.columns(3)
            for idx, f in enumerate(thumb_frames[:12]):
                with cols[idx % 3]:
                    st.image(
                        base64.b64decode(f.thumbnail_b64),  # type: ignore[arg-type]
                        caption=f"Frame {f.frame_number} · {f.zone} · {f.vlm_status}",
                        width="stretch",
                    )
        else:
            st.caption("No video frame thumbnails stored for this session (simulated text-described frames).")

    with tab_search:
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
            limit=100,
        )
        st.write(f"Found **{len(matched)}** matching frame(s).")
        for f in matched:
            st.markdown(f"- **{f.frame_id}** (`{f.timestamp_iso}`, `{f.zone}`, status=`{f.vlm_status}`): {f.description}")

    with tab_telemetry:
        tel_rows = indexer.get_telemetry(session_id=active_session, limit=200)
        if tel_rows:
            st.dataframe(pd.DataFrame(tel_rows), width="stretch")
        else:
            st.write("No telemetry associated with this session.")

    with tab_events:
        ev_rows = indexer.search_events(session_id=active_session, limit=200)
        if ev_rows:
            st.dataframe(pd.DataFrame([e.model_dump() for e in ev_rows]), width="stretch")
        else:
            st.write("No events recorded.")

    with tab_agent:
        st.write("Ask natural-language security questions grounded in SQLite records.")
        preset_col1, preset_col2, preset_col3 = st.columns(3)
        preset = None
        if preset_col1.button("What vehicles entered today?"):
            preset = "What vehicles entered today?"
        if preset_col2.button("Was the blue truck detected more than once?"):
            preset = "Was the blue truck detected more than once?"
        if preset_col3.button("Summarize today's security activity."):
            preset = "Summarize today's security activity."

        chat_key = f"chat_history_{active_session}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        for role, content in st.session_state[chat_key]:
            with st.chat_message(role):
                st.markdown(content)

        user_q = st.chat_input("Ask about vehicles, people, zones, timestamps, or alerts...") or preset
        if user_q:
            st.session_state[chat_key].append(("user", user_q))
            resp = agent.ask(user_q, session_id=active_session, conversation_id=active_session)
            bot_msg = f"{resp.answer}\n\n`mode={resp.mode}` · `tools={resp.tools_called}`"
            st.session_state[chat_key].append(("assistant", bot_msg))
            st.rerun()


if __name__ == "__main__":
    render_dashboard()
