"""UI helper tests and non-destructive Streamlit AppTest integration checks."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from drone_analyst.config import ROOT
from drone_analyst.dashboard import app as dashboard_app
from drone_analyst.dashboard import ui_helpers
from drone_analyst.dashboard.ui_helpers import (
    build_telemetry_display_rows,
    compute_session_kpis,
    probe_system_health,
    sync_streamlit_secrets_to_env,
)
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


def test_root_streamlit_entrypoint_seeds_empty_db_once_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib

    entry_mod = importlib.import_module("streamlit_app")
    assert hasattr(entry_mod, "render_dashboard")

    fresh_db = tmp_path / "fresh_cloud.db"
    monkeypatch.setenv("DRONE_ANALYST_DB_PATH", str(fresh_db))
    monkeypatch.setenv("DRONE_ANALYST_ENABLE_API_HEALTH", "false")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VLM_PROVIDER", "none")
    monkeypatch.setenv("LLM_PROVIDER", "none")

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=25)
    at.run()
    assert not at.exception
    md = "\n".join(m.value for m in at.markdown)
    assert "demo-vid-patrol" in md or "demo-sim-patrol" in md
    assert "STANDALONE (Direct DB)" in md

    # Rerun must NOT create duplicate seeded sessions
    at.run()
    assert not at.exception

    check_idx = FrameIndexer(fresh_db)
    try:
        sessions = check_idx.list_sessions()
        sids = [s["session_id"] for s in sessions]
        assert sorted(sids) == ["demo-sim-patrol", "demo-vid-patrol"]
        proc = DroneVideoProcessor(indexer=check_idx)
        assert dashboard_app.ensure_demo_data_initialized(check_idx, proc) is False
    finally:
        check_idx.close()


def test_ensure_demo_data_does_not_seed_populated_db(tmp_path: Path):
    db_file = tmp_path / "existing.db"
    idx = FrameIndexer(db_file)
    try:
        proc = DroneVideoProcessor(indexer=idx)
        proc.process_simulated_frames(default_simulated_scenario(), session_id="custom-existing")
        assert dashboard_app.ensure_demo_data_initialized(idx, proc) is False
        assert [s["session_id"] for s in idx.list_sessions()] == ["custom-existing"]
    finally:
        idx.close()


def test_sync_streamlit_secrets_respects_env_and_never_requires_keys(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("GEMINI_API_KEY", "from-local-env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VLM_PROVIDER", raising=False)
    monkeypatch.delenv("UNRELATED_SECRET", raising=False)

    fake_secrets = {
        "GEMINI_API_KEY": "from-cloud-secrets-must-not-overwrite",
        "VLM_PROVIDER": "openai",
        "openai": {"OPENAI_API_KEY": "from-nested-secrets"},
        "UNRELATED_SECRET": "ignored",
    }
    monkeypatch.setattr(ui_helpers.st, "secrets", fake_secrets)
    sync_streamlit_secrets_to_env()

    import os

    assert os.environ["GEMINI_API_KEY"] == "from-local-env"
    assert os.environ["OPENAI_API_KEY"] == "from-nested-secrets"
    assert os.environ["VLM_PROVIDER"] == "openai"
    assert "UNRELATED_SECRET" not in os.environ

    class _MissingSecrets:
        def items(self):
            raise FileNotFoundError("No secrets.toml")

    monkeypatch.setattr(ui_helpers.st, "secrets", _MissingSecrets())
    sync_streamlit_secrets_to_env()


def test_cloud_diagnostics_avoids_repeated_localhost_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ui_helpers._API_HEALTH_CACHE.clear()
    idx = FrameIndexer(tmp_path / "diag.db")
    try:
        calls = 0

        def _fake_urlopen(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise OSError("connection refused")

        monkeypatch.setattr(ui_helpers.urllib.request, "urlopen", _fake_urlopen)
        monkeypatch.setenv("API_HOST", "127.0.0.1")
        monkeypatch.setenv("API_PORT", "8000")
        monkeypatch.delenv("DRONE_ANALYST_ENABLE_API_HEALTH", raising=False)
        monkeypatch.delenv("STREAMLIT_SHARING_MODE", raising=False)

        h1 = probe_system_health(idx, check_api=True)
        h2 = probe_system_health(idx, check_api=True)
        assert calls == 1
        assert h1.api_label == "STANDALONE (Direct DB)"
        assert h1.api_state == "cyan"
        assert h2.api_label == "STANDALONE (Direct DB)"

        # Explicit disable skips probing altogether
        ui_helpers._API_HEALTH_CACHE.clear()
        calls = 0
        monkeypatch.setenv("DRONE_ANALYST_ENABLE_API_HEALTH", "false")
        h3 = probe_system_health(idx, check_api=True)
        assert calls == 0
        assert h3.api_label == "STANDALONE (Direct DB)"

        # Explicit enable reports UNREACHABLE warning when API is expected
        ui_helpers._API_HEALTH_CACHE.clear()
        monkeypatch.setenv("DRONE_ANALYST_ENABLE_API_HEALTH", "true")
        h4 = probe_system_health(idx, check_api=True)
        assert calls == 1
        assert h4.api_label == "UNREACHABLE (:8000)"
        assert h4.api_state == "warn"
    finally:
        idx.close()
        ui_helpers._API_HEALTH_CACHE.clear()
