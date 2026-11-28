"""UI helper tests and non-destructive Streamlit AppTest integration checks."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from drone_analyst.config import ROOT
from drone_analyst.dashboard.ui_helpers import build_telemetry_display_rows, compute_session_kpis
from drone_analyst.indexer import FrameIndexer
from drone_analyst.video_processor import DroneVideoProcessor, default_simulated_scenario


def test_kpi_and_telemetry_helpers_use_real_data_without_fabrication(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "ui_helpers.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        proc.process_simulated_frames(default_simulated_scenario(), session_id="ui-sim")
        frames = indexer.search_frames(session_id="ui-sim", limit=100)
        events = indexer.search_events(session_id="ui-sim", limit=100)
        alerts = indexer.get_alerts(session_id="ui-sim", limit=100)

        kpis = compute_session_kpis(frames, events, alerts)
        assert kpis.total_frames == 6
        assert kpis.events_detected == len(events)
        assert kpis.open_alerts == len(alerts)
        assert kpis.telemetry_coverage_pct == 100.0
        assert kpis.active_tracks >= 3

        tel_rows = build_telemetry_display_rows(frames)
        assert len(tel_rows) == 6
        assert all(r["speed"] == "Unavailable" for r in tel_rows)
        assert all(r["battery"] == "Unavailable" for r in tel_rows)
        assert all(r["signal"] == "Unavailable" for r in tel_rows)
        assert all(r["drone_id"] == "flyt-drone-01" for r in tel_rows)
    finally:
        indexer.close()


def test_streamlit_dashboard_navigation_sessions_alerts_and_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_file = tmp_path / "dashboard_test.db"
    monkeypatch.setenv("DRONE_ANALYST_DB_PATH", str(db_file))
    monkeypatch.setenv("VLM_PROVIDER", "none")
    monkeypatch.setenv("LLM_PROVIDER", "none")

    indexer = FrameIndexer(db_file)
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        proc.process_simulated_frames(default_simulated_scenario(), session_id="ui-sim-1")
        proc.process_video(
            ROOT / "datasets" / "demo" / "patrol_demo.mp4",
            session_id="ui-vid-1",
            sample_every_n_frames=20,
            max_frames=6,
            enable_vlm=False,
        )
    finally:
        indexer.close()

    at = AppTest.from_file(str(ROOT / "src" / "drone_analyst" / "dashboard" / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Default page: Security Overview with KPI cards & Priority Alerts on ui-vid-1
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Active Tracks" in markdown_text
    assert "Events Detected" in markdown_text
    assert "Open Alerts" in markdown_text
    assert "Telemetry Health" in markdown_text
    metric_pairs = {m.label: m.value for m in at.metric}
    assert metric_pairs.get("Drone ID") == "flyt-drone-01"
    assert metric_pairs.get("Speed / Battery") == "Unavailable"
    assert "Unavailable" in metric_pairs.get("Signal / Sync Δ", "")

    # Refresh control preserves state without error
    refresh_btn = next(b for b in at.button if b.label == "Refresh")
    refresh_btn.click().run()
    assert not at.exception

    # Live Patrol on ui-vid-1: frame stepping (Next) and Zone Overlay toggle
    at.radio[0].set_value("Live Patrol").run()
    assert not at.exception
    next_btn = next(b for b in at.button if b.label == "Next")
    next_btn.click().run()
    assert not at.exception
    overlay_cb = next(c for c in at.checkbox if c.label == "Zone Overlay")
    overlay_cb.check().run()
    assert not at.exception
    assert len(at.dataframe) >= 2  # objects table + telemetry table

    # Switch active session via top header selectbox and verify Live Patrol updates to ui-sim-1
    at.selectbox[0].set_value("ui-sim-1").run()
    assert not at.exception
    assert at.selectbox[0].value == "ui-sim-1"
    sim_md = "\n".join(m.value for m in at.markdown).lower()
    assert "ui-sim-1" in sim_md
    assert "blue pickup truck" in sim_md

    # Events & Search: FTS5 query and Event Type filter
    at.radio[0].set_value("Events & Search").run()
    assert not at.exception
    fts_input = next(t for t in at.text_input if t.label == "FTS5 description query")
    fts_input.set_value("blue truck").run()
    assert not at.exception
    assert "Found **2** matching frame(s)" in "\n".join(m.value for m in at.markdown)
    evt_filter = next(s for s in at.selectbox if s.label == "Event Type")
    evt_filter.set_value("object_observed").run()
    assert not at.exception

    # Verify Alert Center inspect action expands evidence for ui-sim-1
    at.radio[0].set_value("Alert Center").run()
    assert not at.exception
    inspect_buttons = [b for b in at.button if b.label == "Inspect"]
    assert len(inspect_buttons) >= 1
    inspect_buttons[0].click().run()
    assert not at.exception
    assert len(at.json) >= 1

    # Verify Settings renders VLM & rules controls
    at.radio[0].set_value("Settings").run()
    assert not at.exception
    assert len(at.json) >= 2

    # Verify Agent Analyst executes real grounded tool call scoped per session
    at.radio[0].set_value("Agent Analyst").run()
    assert not at.exception
    at.chat_input[0].set_value("What vehicles entered today?").run()
    assert not at.exception
    chat_outputs = "\n".join(m.value for m in at.markdown)
    assert "blue pickup truck" in chat_outputs.lower()
    assert "session=ui-sim-1" in chat_outputs.lower()

    # Switch back to video session in Agent Analyst -> isolated conversation history & data
    at.selectbox[0].set_value("ui-vid-1").run()
    assert not at.exception
    at.chat_input[0].set_value("What vehicles entered today?").run()
    assert not at.exception
    vid_chat = "\n".join(m.value for m in at.markdown).lower()
    assert "session=ui-vid-1" in vid_chat
    assert "white delivery van" not in vid_chat
