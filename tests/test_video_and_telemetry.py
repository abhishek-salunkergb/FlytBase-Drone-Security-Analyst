"""Tests for OpenCV frame extraction, telemetry association, VLM failure handling, and uploads."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from drone_analyst.config import ROOT, SecurityRulesConfig
from drone_analyst.dashboard.app import _resolve_dashboard_vlm
from drone_analyst.indexer import FrameIndexer
from drone_analyst.telemetry import associate_telemetry, simulate_telemetry_stream
from drone_analyst.video_processor import (
    DroneVideoProcessor,
    VideoProcessingError,
    default_simulated_scenario,
    save_uploaded_video_safely,
)
from drone_analyst.vision.spatial import ZoneDefinition
from drone_analyst.vlm import (
    GeminiVLMClient,
    OpenAIVLMClient,
    UnavailableVLMClient,
    VLMResult,
    _parse_vlm_json,
    build_vlm_client,
)


class _FailingVLM:
    def describe_frame(self, frame: np.ndarray, context: str = "") -> VLMResult:
        return VLMResult(status="unavailable", error="Simulated 503 API outage", provider="mock")


class _SuccessVLM:
    def describe_frame(self, frame: np.ndarray, context: str = "") -> VLMResult:
        return VLMResult(
            status="ok",
            description="Forklift and red sedan observed near warehouse lane.",
            objects=[
                {"class_name": "forklift", "descriptor": "yellow forklift", "confidence": 0.94},
                {"class_name": "car", "descriptor": "red sedan", "confidence": 0.88},
            ],
            provider="mock",
            model="mock-vlm",
        )


def test_opencv_frame_extraction_and_timestamp_handling(tmp_path: Path):
    db_path = tmp_path / "test.db"
    indexer = FrameIndexer(db_path)
    try:
        proc = DroneVideoProcessor(indexer=indexer, vlm_client=_FailingVLM())
        base_ts = 1_764_201_600.0
        report = proc.process_video(
            video_path=ROOT / "datasets" / "demo" / "patrol_demo.mp4",
            session_id="vid-demo-1",
            base_timestamp=base_ts,
            sample_every_n_frames=10,
            max_frames=12,
            enable_vlm=True,
        )
        assert report.frames_processed == 12
        assert report.vlm_ok_frames == 0
        assert report.vlm_unavailable_frames == 12

        frames = indexer.search_frames(session_id="vid-demo-1")
        assert len(frames) == 12
        assert all(frames[i].timestamp < frames[i + 1].timestamp for i in range(len(frames) - 1))
        assert all(f.vlm_status == "unavailable" for f in frames)
        assert all("Simulated 503 API outage" in (f.vlm_error or "") for f in frames)
        assert all("[CV-only | VLM unavailable]" in f.description for f in frames)

        # Ensure object_observed events are preserved alongside spatial transitions
        obs_events = indexer.search_events(event_type="object_observed", session_id="vid-demo-1")
        assert len(obs_events) >= 12
    finally:
        indexer.close()


def test_vlm_ok_merges_non_overlapping_objects(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "vlm_ok.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer, vlm_client=_SuccessVLM())
        report = proc.process_video(
            video_path=ROOT / "datasets" / "demo" / "patrol_demo.mp4",
            session_id="vid-vlm-ok",
            sample_every_n_frames=20,
            max_frames=3,
            enable_vlm=True,
        )
        assert report.vlm_ok_frames == 3
        frames = indexer.search_frames(session_id="vid-vlm-ok")
        assert all(f.vlm_status == "ok" for f in frames)
        assert all("Forklift and red sedan" in f.description for f in frames)
        assert any(o.class_name == "car" for o in frames[0].detected_objects)
    finally:
        indexer.close()


def test_telemetry_simulation_and_closest_association():
    cfg = SecurityRulesConfig(max_association_delta_seconds=2.0)
    stream = simulate_telemetry_stream(
        start_timestamp=1000.0, duration_seconds=10.0, sample_interval_seconds=2.0, config=cfg
    )
    assert len(stream) >= 5

    # Out-of-order copy still finds closest record
    reversed_stream = list(reversed(stream))
    match, delta = associate_telemetry(1003.8, reversed_stream, max_delta_seconds=2.0)
    assert match is not None
    assert match.timestamp == 1004.0
    assert delta == pytest.approx(0.2, abs=1e-4)

    stale_match, stale_delta = associate_telemetry(1050.0, stream, max_delta_seconds=2.0)
    assert stale_match is None
    assert stale_delta == pytest.approx(40.0, abs=1e-4)

    empty_match, empty_delta = associate_telemetry(1000.0, [], max_delta_seconds=2.0)
    assert empty_match is None
    assert empty_delta is None


def test_invalid_inputs_upload_limits_and_offline_vlm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    vlm = build_vlm_client("gemini")
    res = vlm.describe_frame(np.zeros((64, 64, 3), dtype=np.uint8))
    assert res.status == "unavailable"
    assert res.description is None

    with pytest.raises(VideoProcessingError):
        save_uploaded_video_safely("bad.exe", b"123")
    with pytest.raises(VideoProcessingError):
        save_uploaded_video_safely("empty.mp4", b"")
    with pytest.raises(VideoProcessingError):
        save_uploaded_video_safely("huge.mp4", b"x" * 200, max_bytes=100)

    saved = save_uploaded_video_safely("ok.mp4", b"1234", max_bytes=100)
    assert saved.exists()
    saved.unlink()

    indexer = FrameIndexer(tmp_path / "err.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        with pytest.raises(VideoProcessingError):
            proc.process_video(tmp_path / "nonexistent.mp4")

        corrupt = tmp_path / "corrupt.mp4"
        corrupt.write_bytes(b"not a valid video stream")
        with pytest.raises(VideoProcessingError):
            proc.process_video(corrupt)

        with pytest.raises(VideoProcessingError):
            proc.process_simulated_frames([])
    finally:
        indexer.close()


def test_simulated_frame_processing(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "sim.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        report = proc.process_simulated_frames(default_simulated_scenario(), session_id="sim-patrol-1")
        assert report.frames_processed == 6
        assert report.alerts_count >= 3
        frames = indexer.search_frames(session_id="sim-patrol-1")
        assert len(frames) == 6
        assert all(f.vlm_status == "simulated" for f in frames)
        assert all(f.telemetry is not None for f in frames)
        assert all(f.thumbnail_b64 is None for f in frames)
    finally:
        indexer.close()


def test_demo_video_uses_stationary_hover_telemetry_and_stores_thumbnails(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "hover.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        report = proc.process_video(
            video_path=ROOT / "datasets" / "demo" / "patrol_demo.mp4",
            session_id="vid-hover",
            sample_every_n_frames=10,
            max_frames=10,
            enable_vlm=False,
        )
        assert report.frames_processed == 10
        frames = indexer.search_frames(session_id="vid-hover")
        # Telemetry must stay at stationary hover_monitoring rather than drifting across perimeter_north
        assert all(f.telemetry is not None and f.telemetry.zone == "hover_monitoring" for f in frames)
        assert all(f.telemetry is not None and f.telemetry.flight_status == "HOVER_INSPECT" for f in frames)
        assert not any(f.zone == "perimeter_north" for f in frames)
        assert all(f.thumbnail_b64 for f in frames)
    finally:
        indexer.close()


def test_dashboard_vlm_resolution_respects_provider_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLM_PROVIDER", "none")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    client_off, ready_off, msg_off = _resolve_dashboard_vlm(False, "gemini")
    assert isinstance(client_off, UnavailableVLMClient)
    assert ready_off is False
    assert "disabled" in msg_off.lower()

    client_nokey, ready_nokey, msg_nokey = _resolve_dashboard_vlm(True, "gemini")
    assert isinstance(client_nokey, UnavailableVLMClient)
    assert ready_nokey is False
    assert "not set" in msg_nokey.lower()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value")
    client_on, ready_on, msg_on = _resolve_dashboard_vlm(True, "gemini")
    assert isinstance(client_on, GeminiVLMClient)
    assert ready_on is True
    assert "ready" in msg_on.lower()


def test_parse_vlm_json_handles_fenced_and_malformed_outputs():
    fenced = '```json\n{"description": "White van parked near dock.", "objects": [{"class_name": "van", "descriptor": "white van", "confidence": 0.91}]}\n```'
    desc, objs = _parse_vlm_json(fenced)
    assert desc == "White van parked near dock."
    assert len(objs) == 1
    assert objs[0]["class_name"] == "van"

    desc_bad_objs, bad_objs = _parse_vlm_json('{"description": "Clear lot.", "objects": "none"}')
    assert desc_bad_objs == "Clear lot."
    assert bad_objs == []

    desc_plain, plain_objs = _parse_vlm_json("Person walking near main gate.")
    assert desc_plain == "Person walking near main gate."
    assert plain_objs == []

    prose_fenced = (
        "Here is the security analysis for this frame:\n"
        '```json\n{"description": "Red car near north perimeter.", "objects": [{"class_name": "car", "descriptor": "red car", "confidence": 0.9}]}\n```\n'
        "Let me know if you need more details."
    )
    desc_pf, objs_pf = _parse_vlm_json(prose_fenced)
    assert desc_pf == "Red car near north perimeter."
    assert len(objs_pf) == 1 and objs_pf[0]["class_name"] == "car"

    prose_inline = 'Analysis: {"description": "Forklift stationary.", "objects": [{"class_name": "forklift"}]}'
    desc_pi, objs_pi = _parse_vlm_json(prose_inline)
    assert desc_pi == "Forklift stationary."
    assert objs_pi == [{"class_name": "forklift"}]


def test_openai_vlm_client_mocked_response_and_failure(monkeypatch: pytest.MonkeyPatch):
    captured_kwargs: dict[str, object] = {}

    class _FakeMessage:
        content = '```json\n{"description": "Blue pickup truck at gate.", "objects": [{"class_name": "truck", "descriptor": "blue pickup truck", "confidence": 0.93}]}\n```'

    class _FakeChoice:
        message = _FakeMessage()

    class _FakeResponse:
        choices = [_FakeChoice()]

    class _FakeCompletions:
        def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            return _FakeResponse()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, api_key: str, base_url=None, timeout: float = 20.0):
            captured_kwargs["api_key"] = api_key
            captured_kwargs["timeout"] = timeout
            self.chat = _FakeChat()

    fake_mod = types.ModuleType("openai")
    fake_mod.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_mod)

    client = OpenAIVLMClient(api_key="mock-key", model="gpt-4o-mini", timeout_seconds=15.0)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    ok_res = client.describe_frame(frame, context="zone=main_gate")
    assert ok_res.status == "ok"
    assert ok_res.description == "Blue pickup truck at gate."
    assert ok_res.objects[0]["class_name"] == "truck"
    assert captured_kwargs["timeout"] == 15.0
    assert captured_kwargs["model"] == "gpt-4o-mini"

    class _ErrorOpenAI:
        def __init__(self, **kwargs):
            raise RuntimeError("Simulated 429 rate limit")

    fake_err_mod = types.ModuleType("openai")
    fake_err_mod.OpenAI = _ErrorOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_err_mod)

    err_res = client.describe_frame(frame)
    assert err_res.status == "unavailable"
    assert err_res.description is None
    assert "429 rate limit" in (err_res.error or "")


def test_gemini_vlm_client_mocked_responses_and_errors(monkeypatch: pytest.MonkeyPatch):
    def _install_fake_google(generate_fn):
        google_pkg = types.ModuleType("google")
        genai_mod = types.ModuleType("google.genai")
        types_mod = types.ModuleType("google.genai.types")

        class _HttpOptions:
            def __init__(self, timeout: int):
                self.timeout = timeout

        class _Part:
            @staticmethod
            def from_bytes(data: bytes, mime_type: str):
                return {"data": data, "mime_type": mime_type}

        class _Models:
            def generate_content(self, **kwargs):
                return generate_fn(**kwargs)

        class _Client:
            def __init__(self, api_key: str, http_options=None):
                self.api_key = api_key
                self.http_options = http_options
                self.models = _Models()

        types_mod.HttpOptions = _HttpOptions  # type: ignore[attr-defined]
        types_mod.Part = _Part  # type: ignore[attr-defined]
        genai_mod.Client = _Client  # type: ignore[attr-defined]
        genai_mod.types = types_mod  # type: ignore[attr-defined]
        google_pkg.genai = genai_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "google", google_pkg)
        monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
        monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    client = GeminiVLMClient(api_key="mock-gem-key", model="gemini-2.5-flash", timeout_seconds=12.0)

    # 1. Success with prose + fenced JSON
    _install_fake_google(
        lambda **_: types.SimpleNamespace(
            text='Frame summary:\n```json\n{"description": "Worker near gate.", "objects": [{"class_name": "person", "descriptor": "worker", "confidence": 0.92}]}\n```'
        )
    )
    ok_res = client.describe_frame(frame, context="zone=main_gate")
    assert ok_res.status == "ok"
    assert ok_res.description == "Worker near gate."
    assert ok_res.objects[0]["class_name"] == "person"

    # 2. Empty response -> explicit status="error"
    _install_fake_google(lambda **_: types.SimpleNamespace(text="   "))
    empty_res = client.describe_frame(frame)
    assert empty_res.status == "error"
    assert empty_res.description is None
    assert "empty" in (empty_res.error or "").lower()

    # 3. Malformed non-JSON text -> preserves raw text without fabricating objects
    _install_fake_google(lambda **_: types.SimpleNamespace(text="Unstructured text {broken json"))
    mal_res = client.describe_frame(frame)
    assert mal_res.status == "ok"
    assert mal_res.description == "Unstructured text {broken json"
    assert mal_res.objects == []

    # 4. Timeout / exception -> explicit status="unavailable", no fabricated description
    def _raise_timeout(**_):
        raise TimeoutError("Gemini request timed out")

    _install_fake_google(_raise_timeout)
    err_res = client.describe_frame(frame)
    assert err_res.status == "unavailable"
    assert err_res.description is None
    assert "timed out" in (err_res.error or "").lower()


def test_continuous_zone_membership_entry_dwell_exit_reentry(tmp_path: Path):
    video_path = tmp_path / "zone_lifecycle.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (320, 240))
    # Frames: 0=outside, 1..4=inside (entry, 2 intermediate/dwell frames), 5=exit, 6=re-entry
    positions = [(30, 100), (140, 100), (145, 100), (150, 100), (155, 100), (30, 100), (140, 100)]
    for cx, cy in positions:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (cx, cy), (cx + 30, cy + 50), (25, 25, 220), -1)  # crimson -> person
        writer.write(frame)
    writer.release()

    cfg = SecurityRulesConfig(
        restricted_zones={"restricted_zone"},
        spatial_zones=[
            ZoneDefinition(
                "restricted_zone",
                [(100.0, 50.0), (250.0, 50.0), (250.0, 200.0), (100.0, 200.0)],
                classes={"person"},
                dwell_seconds=2.0,
            )
        ],
        loitering_threshold_seconds=2.0,
        restricted_hours_enabled=False,
        alert_cooldown_seconds=0.0,
    )
    indexer = FrameIndexer(tmp_path / "zone_life.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer, rules_config=cfg)
        proc.process_video(video_path, session_id="s-zone", base_timestamp=1000.0, sample_every_n_frames=1, enable_vlm=False)
        frames = indexer.search_frames(session_id="s-zone", limit=20)
        zones = [f.zone for f in frames]
        assert zones == [
            "hover_monitoring",  # Frame 0: outside
            "restricted_zone",   # Frame 1: zone_enter
            "restricted_zone",   # Frame 2: intermediate frame (must NOT revert)
            "restricted_zone",   # Frame 3: dwell reached
            "restricted_zone",   # Frame 4: post-dwell still inside
            "hover_monitoring",  # Frame 5: zone_exit
            "restricted_zone",   # Frame 6: re-entry
        ]
    finally:
        indexer.close()
