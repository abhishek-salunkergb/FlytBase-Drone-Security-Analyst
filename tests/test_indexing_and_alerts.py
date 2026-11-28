"""Tests for SQLite+FTS5 persistence, large summaries, same-frame matching, and alerts."""

from __future__ import annotations

from pathlib import Path

from drone_analyst.alert_engine import SecurityAlertEngine, is_restricted_hour
from drone_analyst.config import SecurityRulesConfig
from drone_analyst.indexer import FrameIndexer
from drone_analyst.summarizer import build_session_summary
from drone_analyst.tracking_service import CrossFrameEntityLinker
from drone_analyst.video_processor import (
    DroneVideoProcessor,
    SimulatedFrameInput,
    default_simulated_scenario,
)
from drone_analyst.vision.detector import VisualDetection
from drone_analyst.vision.spatial import PerimeterLine, SpatialMonitor, ZoneDefinition
from drone_analyst.vision.tracker import IoUCentroidTracker, TrackedObject


def test_sqlite_persistence_across_reopen_and_search(tmp_path: Path):
    db_file = tmp_path / "persist.db"
    indexer = FrameIndexer(db_file)
    proc = DroneVideoProcessor(indexer=indexer)
    base_ts = 1_764_201_600.0
    proc.process_simulated_frames(default_simulated_scenario(base_ts), session_id="s-persist")
    indexer.close()

    reopened = FrameIndexer(db_file)
    try:
        truck_frames = reopened.search_frames(query="blue truck", session_id="s-persist")
        assert len(truck_frames) == 2

        person_frames = reopened.search_frames(obj="person", session_id="s-persist")
        assert len(person_frames) == 2

        window_frames = reopened.search_frames(
            start_ts=base_ts + 40.0,
            end_ts=base_ts + 90.0,
            session_id="s-persist",
        )
        assert len(window_frames) == 3

        gate_frames = reopened.search_frames(zone="main_gate", session_id="s-persist")
        assert len(gate_frames) == 2

        obs_frames = reopened.search_frames(event_type="object_observed", session_id="s-persist")
        assert len(obs_frames) >= 4
    finally:
        reopened.close()


def test_summary_covers_full_timerange_over_500_frames(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "s550.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        base_ts = 1_764_201_600.0  # 00:00:00Z
        frames = [
            SimulatedFrameInput(base_ts + i, f"Scan {i}", "main_gate") for i in range(550)
        ]
        proc.process_simulated_frames(frames, session_id="s550")
        summary = build_session_summary(indexer, "s550")
        # 549 seconds after 00:00:00 == 00:09:09
        assert "00:09:09" in summary.one_sentence
        assert summary.stats["frames"] == 550
    finally:
        indexer.close()


def test_probable_match_vs_confirmed_track_and_same_frame_rejection():
    linker = CrossFrameEntityLinker(max_probable_gap_seconds=600.0)

    t1 = TrackedObject(1, VisualDetection((10, 10, 50, 50), 0.95, 2, "car"), [(30, 30)])
    first = linker.link_cv_tracks([t1], timestamp=100.0, zone="main_gate", frame_id="f1")
    assert first[0].match_type == "confirmed_track"
    assert first[0].match_confidence == 1.0

    t1_next = TrackedObject(1, VisualDetection((15, 10, 55, 50), 0.95, 2, "car"), [(30, 30), (35, 30)])
    second = linker.link_cv_tracks([t1_next], timestamp=101.0, zone="main_gate", frame_id="f2")
    assert second[0].match_type == "confirmed_track"
    assert second[0].probable_match_id == first[0].probable_match_id

    t7 = TrackedObject(7, VisualDetection((200, 10, 240, 50), 0.92, 2, "car"), [(220, 30)])
    reacquired = linker.link_cv_tracks([t7], timestamp=160.0, zone="main_gate", frame_id="f3")
    assert reacquired[0].match_type == "probable_match"
    assert reacquired[0].match_confidence is not None
    assert reacquired[0].match_confidence < 1.0
    assert "not confirmed same physical object" in (reacquired[0].match_evidence or "").lower()

    # Two visually similar vehicles in the SAME frame must NOT merge into one probable_match_id
    same_frame = linker.link_semantic_objects(
        [
            {"class_name": "truck", "descriptor": "blue truck"},
            {"class_name": "truck", "descriptor": "blue truck"},
        ],
        timestamp=300.0,
        zone="main_gate",
        frame_id="f4",
    )
    assert len(same_frame) == 2
    assert same_frame[0].probable_match_id != same_frame[1].probable_match_id
    assert same_frame[1].match_type == "unlinked"


def test_configurable_local_timezone_midnight_crossing():
    # 2025-11-26T18:00:00Z == 23:30 IST (Asia/Kolkata, UTC+5:30)
    ts_1800_utc = 1_764_180_000.0
    assert is_restricted_hour(ts_1800_utc, 22, 6, tz_name="UTC") is False
    assert is_restricted_hour(ts_1800_utc, 22, 6, tz_name="Asia/Kolkata") is True


def test_alert_rules_loitering_repeated_vehicle_and_dedup(tmp_path: Path):
    cfg = SecurityRulesConfig(
        restricted_zones={"restricted_zone"},
        loitering_threshold_seconds=5.0,
        restricted_hours_enabled=True,
        restricted_hours_timezone="UTC",
        restricted_hours_start=22,
        restricted_hours_end=6,
        repeated_vehicle_min_observations=2,
        repeated_vehicle_reentry_gap_seconds=10.0,
        alert_cooldown_seconds=60.0,
    )
    indexer = FrameIndexer(tmp_path / "alerts.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer, rules_config=cfg)
        base_ts = 1_764_201_600.0
        frames = [
            SimulatedFrameInput(base_ts + 1.0, "Person enters restricted zone.", "restricted_zone", [{"class_name": "person", "track_id": 10}]),
            SimulatedFrameInput(base_ts + 3.0, "Person still in restricted zone.", "restricted_zone", [{"class_name": "person", "track_id": 10}]),
            SimulatedFrameInput(base_ts + 7.0, "Person loitering in restricted zone.", "restricted_zone", [{"class_name": "person", "track_id": 10}]),
            SimulatedFrameInput(base_ts + 10.0, "Blue truck entering main gate.", "main_gate", [{"class_name": "truck", "descriptor": "blue truck"}]),
            SimulatedFrameInput(base_ts + 35.0, "Blue truck re-entering main gate.", "main_gate", [{"class_name": "truck", "descriptor": "blue truck"}]),
        ]
        proc.process_simulated_frames(frames, session_id="s-rules")
        alerts = indexer.get_alerts(session_id="s-rules")
        rule_counts: dict[str, int] = {}
        for a in alerts:
            rule_counts[a.rule_name] = rule_counts.get(a.rule_name, 0) + 1

        assert rule_counts.get("restricted_zone_person") == 1
        assert rule_counts.get("person_loitering") == 1
        assert rule_counts.get("restricted_hours_activity", 0) >= 1
        assert rule_counts.get("repeated_vehicle_entry") == 1
    finally:
        indexer.close()


def test_duplicate_alert_prevention_directly():
    cfg = SecurityRulesConfig(alert_cooldown_seconds=30.0, restricted_hours_enabled=False)
    engine = SecurityAlertEngine(cfg)
    linker = CrossFrameEntityLinker()

    t = TrackedObject(1, VisualDetection((0, 0, 10, 10), 0.9, 0, "person"), [(5, 5)])
    objs = linker.link_cv_tracks([t], timestamp=1000.0, zone="restricted_zone", frame_id="f1")

    _, a1 = engine.evaluate_frame("s1", "f1", 1000.0, "restricted_zone", objs, [])
    _, a2 = engine.evaluate_frame("s1", "f2", 1010.0, "restricted_zone", objs, [])
    _, a3 = engine.evaluate_frame("s1", "f3", 1035.0, "restricted_zone", objs, [])

    assert len([a for a in a1 if a.rule_name == "restricted_zone_person"]) == 1
    assert len([a for a in a2 if a.rule_name == "restricted_zone_person"]) == 0
    assert len([a for a in a3 if a.rule_name == "restricted_zone_person"]) == 1


def test_tracker_flicker_does_not_trigger_false_repeated_vehicle_entry():
    cfg = SecurityRulesConfig(
        repeated_vehicle_reentry_gap_seconds=15.0,
        restricted_hours_enabled=False,
    )
    engine = SecurityAlertEngine(cfg)
    linker = CrossFrameEntityLinker()
    tracker = IoUCentroidTracker(max_missed_frames=1)
    det = [VisualDetection((10, 10, 80, 50), 0.9, 2, "truck")]

    tr1 = tracker.update(det)
    objs1 = linker.link_cv_tracks(tr1, timestamp=100.0, zone="main_gate", frame_id="f1")
    _, al1 = engine.evaluate_frame("s", "f1", 100.0, "main_gate", objs1, [])
    assert not any(a.rule_name == "repeated_vehicle_entry" for a in al1)

    # Brief 2-frame track loss (0.5s < 15.0s reentry gap) -> new track_id #2, same probable_match_id
    tracker.update([])
    tracker.update([])
    tr2 = tracker.update(det)
    assert tr2[0].track_id != tr1[0].track_id
    objs2 = linker.link_cv_tracks(tr2, timestamp=100.5, zone="main_gate", frame_id="f2")
    assert objs2[0].probable_match_id == objs1[0].probable_match_id
    _, al2 = engine.evaluate_frame("s", "f2", 100.5, "main_gate", objs2, [])
    assert not any(a.rule_name == "repeated_vehicle_entry" for a in al2)

    # Genuine disappearance >= 15.0s later DOES trigger repeated_vehicle_entry
    objs3 = linker.link_cv_tracks(tr2, timestamp=120.0, zone="main_gate", frame_id="f3")
    _, al3 = engine.evaluate_frame("s", "f3", 120.0, "main_gate", objs3, [])
    assert any(a.rule_name == "repeated_vehicle_entry" for a in al3)


def test_genuine_repeated_entries_by_different_vehicles_not_suppressed():
    cfg = SecurityRulesConfig(
        repeated_vehicle_reentry_gap_seconds=15.0,
        alert_cooldown_seconds=60.0,
        restricted_hours_enabled=False,
    )
    engine = SecurityAlertEngine(cfg)
    linker = CrossFrameEntityLinker()

    # Two different vehicles simultaneously at t=100.0 -> distinct PM-VEH-001 and PM-VEH-002
    batch1 = linker.link_semantic_objects(
        [
            {"class_name": "truck", "descriptor": "blue truck"},
            {"class_name": "car", "descriptor": "red sedan"},
        ],
        timestamp=100.0,
        zone="main_gate",
        frame_id="f1",
    )
    engine.evaluate_frame("s", "f1", 100.0, "main_gate", batch1, [])

    # Both re-enter after >= 15s (inside 60s cooldown window) -> BOTH must fire alerts
    batch2_a = linker.link_semantic_objects(
        [{"class_name": "truck", "descriptor": "blue truck"}],
        timestamp=120.0,
        zone="main_gate",
        frame_id="f2",
    )
    _, al_a = engine.evaluate_frame("s", "f2", 120.0, "main_gate", batch2_a, [])

    batch2_b = linker.link_semantic_objects(
        [{"class_name": "car", "descriptor": "red sedan"}],
        timestamp=122.0,
        zone="main_gate",
        frame_id="f3",
    )
    _, al_b = engine.evaluate_frame("s", "f3", 122.0, "main_gate", batch2_b, [])

    assert len([a for a in al_a if a.rule_name == "repeated_vehicle_entry"]) == 1
    assert len([a for a in al_b if a.rule_name == "repeated_vehicle_entry"]) == 1


def test_entity_memory_observations_increment_across_explicit_track_id():
    linker = CrossFrameEntityLinker()
    for i in range(3):
        objs = linker.link_semantic_objects(
            [{"class_name": "person", "descriptor": "worker", "track_id": 10}],
            timestamp=100.0 + i,
            zone="restricted_zone",
            frame_id=f"f{i}",
        )
        assert objs[0].match_type == "confirmed_track"
    eid = objs[0].probable_match_id
    assert eid is not None
    assert linker._entities[eid].observations == 3


def test_duplicate_loitering_suppressed_while_separate_incidents_preserved():
    zone = ZoneDefinition(
        "restricted_zone",
        [(100.0, 100.0), (250.0, 100.0), (250.0, 250.0), (100.0, 250.0)],
        classes={"person"},
        dwell_seconds=2.0,
    )
    cfg = SecurityRulesConfig(
        restricted_zones={"restricted_zone"},
        spatial_zones=[zone],
        loitering_threshold_seconds=2.0,
        alert_cooldown_seconds=5.0,
        restricted_hours_enabled=False,
    )
    monitor = SpatialMonitor([zone], ([] if False else list[PerimeterLine]()))
    engine = SecurityAlertEngine(cfg)
    linker = CrossFrameEntityLinker()

    p1_in = TrackedObject(1, VisualDetection((140, 140, 170, 190), 0.95, 0, "person"), [(155, 165)])
    p1_out = TrackedObject(1, VisualDetection((20, 140, 50, 190), 0.95, 0, "person"), [(35, 165)])
    p2_in = TrackedObject(2, VisualDetection((180, 140, 210, 190), 0.95, 0, "person"), [(195, 165)])

    all_loiter_alerts = []
    # Continuous presence across t=100, 103 (dwell fires), 115, 130 (>> 5s cooldown):
    # MUST produce only ONE loitering alert for track #1's continuous incident.
    for idx, ts in enumerate((100.0, 103.0, 115.0, 130.0)):
        sev = monitor.evaluate([p1_in], timestamp=ts)
        objs = linker.link_cv_tracks([p1_in], timestamp=ts, zone="restricted_zone", frame_id=f"f{idx}")
        _, alerts = engine.evaluate_frame("s", f"f{idx}", ts, "restricted_zone", objs, sev)
        all_loiter_alerts.extend(a for a in alerts if a.rule_name == "person_loitering")
    assert len(all_loiter_alerts) == 1

    # Different entity (track #2) in the same zone fires its own legitimate alert
    monitor.evaluate([p1_in, p2_in], timestamp=131.0)
    objs_p2 = linker.link_cv_tracks([p1_in, p2_in], timestamp=134.0, zone="restricted_zone", frame_id="f_p2")
    sev_p2 = monitor.evaluate([p1_in, p2_in], timestamp=134.0)
    _, al_p2 = engine.evaluate_frame("s", "f_p2", 134.0, "restricted_zone", objs_p2, sev_p2)
    assert len([a for a in al_p2 if a.rule_name == "person_loitering"]) == 1

    # Track #1 exits and later re-enters (> cooldown) -> separate incident MUST fire
    sev_exit = monitor.evaluate([p1_out], timestamp=140.0)
    objs_exit = linker.link_cv_tracks([p1_out], timestamp=140.0, zone="hover_monitoring", frame_id="f_exit")
    engine.evaluate_frame("s", "f_exit", 140.0, "hover_monitoring", objs_exit, sev_exit)

    sev_re1 = monitor.evaluate([p1_in], timestamp=150.0)
    objs_re1 = linker.link_cv_tracks([p1_in], timestamp=150.0, zone="restricted_zone", frame_id="f_re1")
    engine.evaluate_frame("s", "f_re1", 150.0, "restricted_zone", objs_re1, sev_re1)

    sev_re2 = monitor.evaluate([p1_in], timestamp=153.0)
    objs_re2 = linker.link_cv_tracks([p1_in], timestamp=153.0, zone="restricted_zone", frame_id="f_re2")
    _, al_re2 = engine.evaluate_frame("s", "f_re2", 153.0, "restricted_zone", objs_re2, sev_re2)
    assert len([a for a in al_re2 if a.rule_name == "person_loitering"]) == 1


def test_sql_time_window_completeness_over_50_records_and_pagination(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "multiday_50.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        # Day 1 00:30 UTC: 2 midnight-window truck/alert frames
        # Day 1 11:00 UTC: 65 daytime frames with trucks/alerts (would consume LIMIT 50 if unfiltered)
        # Day 2 00:45 UTC: 2 midnight-window car/alert frames
        d1_night = 1_764_203_400.0  # 2025-11-27T00:30:00Z
        d1_day = 1_764_241_200.0    # 2025-11-27T11:00:00Z
        d2_night = 1_764_290_700.0  # 2025-11-28T00:45:00Z

        frames: list[SimulatedFrameInput] = [
            SimulatedFrameInput(
                d1_night + i * 20.0,
                "Blue truck at restricted_zone on day 1 night.",
                "restricted_zone",
                [{"class_name": "truck", "descriptor": "blue truck"}],
            )
            for i in range(2)
        ]
        frames.extend(
            SimulatedFrameInput(
                d1_day + i * 30.0,
                f"Daytime yellow forklift pass {i} at loading_bay.",
                "loading_bay",
                [{"class_name": "forklift", "descriptor": "yellow forklift"}],
            )
            for i in range(65)
        )
        frames.extend(
            SimulatedFrameInput(
                d2_night + i * 20.0,
                "Red car at restricted_zone on day 2 night.",
                "restricted_zone",
                [{"class_name": "car", "descriptor": "red car"}],
            )
            for i in range(2)
        )
        proc.process_simulated_frames(frames, session_id="s-large")

        night_windows = [
            (1_764_201_600.0, 1_764_208_800.0),  # 2025-11-27 00:00..02:00 UTC
            (1_764_288_000.0, 1_764_295_200.0),  # 2025-11-28 00:00..02:00 UTC
        ]
        matched_frames = indexer.search_frames(session_id="s-large", time_windows=night_windows, limit=10)
        assert len(matched_frames) == 4
        assert any("red car" in f.description.lower() for f in matched_frames)

        matched_vehicles = indexer.get_vehicle_history(session_id="s-large", time_windows=night_windows, limit=10)
        assert len(matched_vehicles) == 4
        assert {v["class_name"] for v in matched_vehicles} == {"truck", "car"}

        matched_alerts = indexer.get_alerts(session_id="s-large", time_windows=night_windows, limit=10)
        assert any("2025-11-28" in a.timestamp_iso for a in matched_alerts)

        # Pagination still works on the 65 daytime frames
        page1 = indexer.search_frames(session_id="s-large", zone="loading_bay", limit=30, offset=0)
        page2 = indexer.search_frames(session_id="s-large", zone="loading_bay", limit=30, offset=30)
        page3 = indexer.search_frames(session_id="s-large", zone="loading_bay", limit=30, offset=60)
        assert len(page1) == 30 and len(page2) == 30 and len(page3) == 5
    finally:
        indexer.close()
