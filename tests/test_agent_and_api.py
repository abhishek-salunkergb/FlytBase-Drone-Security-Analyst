"""Tests for LangChain agent tool calling, isolation, timeouts, concurrency, and path security."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import drone_analyst.api as api_module
from drone_analyst.agent import DroneSecurityAgent
from drone_analyst.api import create_app
from drone_analyst.config import ROOT
from drone_analyst.indexer import FrameIndexer
from drone_analyst.video_processor import (
    DroneVideoProcessor,
    SimulatedFrameInput,
    default_simulated_scenario,
)


class _MockToolCallingChatModel(BaseChatModel):
    """Minimal mock BaseChatModel that issues a real LangChain tool call then summarizes."""

    @property
    def _llm_type(self) -> str:
        return "mock-tool-caller"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _MockToolCallingChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last = messages[-1]
        if last.type == "tool":
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=f"Observed Facts from tool output: {str(last.content)[:400]}"
                        )
                    )
                ]
            )
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_vehicle_history",
                                "args": {"vehicle_query": "blue truck"},
                                "id": "call_mock_1",
                                "type": "tool_call",
                            }
                        ],
                    )
                )
            ]
        )


class _TimeoutChatModel(BaseChatModel):
    """Simulates a provider timeout or outage inside LangChain invocation."""

    @property
    def _llm_type(self) -> str:
        return "mock-timeout"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _TimeoutChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        raise TimeoutError("Simulated upstream LLM timeout")


def test_langchain_agent_invokes_tools_with_mocked_llm_and_handles_timeout(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "lc.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        proc.process_simulated_frames(default_simulated_scenario(), session_id="s-lc")
        agent = DroneSecurityAgent(
            indexer=indexer,
            session_id="s-lc",
            chat_model=_MockToolCallingChatModel(),
        )
        resp = agent.ask("Was the blue truck detected more than once?", session_id="s-lc")
        assert resp.mode == "langchain_llm"
        assert "get_vehicle_history" in resp.tools_called
        assert "blue pickup truck" in resp.answer.lower()

        timeout_agent = DroneSecurityAgent(
            indexer=indexer,
            session_id="s-lc",
            chat_model=_TimeoutChatModel(),
        )
        fallback = timeout_agent.ask("Was the blue truck detected more than once?", session_id="s-lc")
        assert fallback.mode == "llm_error_fallback"
        assert "Simulated upstream LLM timeout" in (fallback.error or "")
        assert "get_vehicle_history" in fallback.tools_called
        assert "blue pickup truck" in fallback.answer.lower()
    finally:
        indexer.close()


def test_agent_assignment_questions_and_session_isolation(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "qa.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        proc.process_simulated_frames(default_simulated_scenario(1_764_201_600.0), session_id="s-qa")
        proc.process_simulated_frames(
            [SimulatedFrameInput(1_764_201_900.0, "Guard checking loading_bay.", "loading_bay")],
            session_id="s-other",
        )
        agent = DroneSecurityAgent(indexer=indexer, session_id="s-qa", chat_model=None)

        q1 = agent.ask("What vehicles entered today?", session_id="s-qa", conversation_id="c1")
        assert "get_vehicle_history" in q1.tools_called
        assert "blue pickup truck" in q1.answer.lower()
        assert "white delivery van" in q1.answer.lower()

        q2 = agent.ask("Was the blue truck detected more than once?", session_id="s-qa", conversation_id="c1")
        assert "probable_match" in q2.answer.lower()
        assert "not confirmed identical physical object" in q2.answer.lower()

        q3 = agent.ask("What happened near the main gate?", session_id="s-qa", conversation_id="c1")
        assert "main_gate" in q3.answer.lower()

        q3_followup = agent.ask("Show telemetry there.", session_id="s-qa", conversation_id="c1")
        assert "get_telemetry" in q3_followup.tools_called
        assert "main_gate" in q3_followup.answer.lower()

        # Switching to s-other on the SAME conversation_id must NOT leak main_gate from s-qa
        isolated = agent.ask("Show telemetry there.", session_id="s-other", conversation_id="c1")
        assert "loading_bay" in isolated.answer.lower()
        assert "main_gate" not in isolated.answer.lower()

        q4 = agent.ask("Show all events between midnight and 2 AM.", session_id="s-qa", conversation_id="c1")
        assert "search_events" in q4.tools_called
        assert "observed events" in q4.answer.lower()

        q5 = agent.ask("Summarize today's security activity.", session_id="s-qa", conversation_id="c1")
        assert "summarize_session" in q5.tools_called
        assert "s-qa" in q5.answer
    finally:
        indexer.close()


def test_fastapi_concurrency_and_path_traversal_protection(tmp_path: Path):
    app = create_app(db_path=tmp_path / "api.db")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        # Concurrent DB writes across 6 worker threads must all succeed cleanly
        def _post_sim(idx: int) -> int:
            return client.post(
                "/api/v1/simulate",
                json={"session_id": f"conc-{idx}", "use_default_scenario": True},
            ).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(_post_sim, range(12)))
        assert statuses == [200] * 12

        frames = client.get("/api/v1/frames", params={"q": "blue truck", "session_id": "conc-0"})
        assert frames.status_code == 200
        assert len(frames.json()) == 2

        alerts = client.get("/api/v1/alerts", params={"session_id": "conc-0"})
        assert alerts.status_code == 200
        assert len(alerts.json()) >= 3

        ask = client.post(
            "/api/v1/agent/ask",
            json={"question": "Summarize today's security activity.", "session_id": "conc-0"},
        )
        assert ask.status_code == 200
        assert "conc-0" in ask.json()["answer"]

        # Missing relative path inside workspace -> 400
        bad = client.post("/api/v1/process-video", json={"video_path": "does/not/exist.mp4"})
        assert bad.status_code == 400

        # Path traversal / outside workspace -> 403
        outside = tmp_path / "secret.mp4"
        outside.write_bytes(b"fake")
        escaped = client.post("/api/v1/process-video", json={"video_path": str(outside)})
        assert escaped.status_code == 403

        # Multipart video upload endpoint -> 200 on valid video, 400 on bad extension/empty
        demo_bytes = (ROOT / "datasets" / "demo" / "patrol_demo.mp4").read_bytes()
        up_ok = client.post(
            "/api/v1/upload-video",
            files={"file": ("patrol_demo.mp4", demo_bytes, "video/mp4")},
            data={"session_id": "up-1", "sample_every_n_frames": "30", "max_frames": "5"},
        )
        assert up_ok.status_code == 200
        assert up_ok.json()["session_id"] == "up-1"
        assert up_ok.json()["frames_processed"] == 5

        up_bad = client.post(
            "/api/v1/upload-video",
            files={"file": ("bad.exe", b"123", "application/octet-stream")},
        )
        assert up_bad.status_code == 400

        # Nonexistent explicit session_id -> 404
        assert client.post("/api/v1/agent/ask", json={"question": "Hello", "session_id": "missing-999"}).status_code == 404
        assert client.get("/api/v1/sessions/missing-999/summary").status_code == 404


def test_fastapi_upload_oversize_returns_413(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 512)
    app = create_app(db_path=tmp_path / "oversize.db")
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/upload-video",
            files={"file": ("too_big.mp4", b"x" * 1024, "video/mp4")},
        )
        assert resp.status_code == 413
        assert "limit" in resp.json()["detail"].lower()


def test_agent_multiday_timezone_and_followup_time_window(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "tz_multi.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        # Asia/Kolkata is UTC+05:30:
        # 2025-11-26T19:00:00Z == 2025-11-27 00:30 IST (inside midnight-2AM IST)
        # 2025-11-27T06:00:00Z == 2025-11-27 11:30 IST (outside)
        # 2025-11-27T19:30:00Z == 2025-11-28 01:00 IST (inside midnight-2AM IST on Day 2)
        frames = [
            SimulatedFrameInput(1_764_183_600.0, "Blue truck at main_gate day 1.", "main_gate", [{"class_name": "truck", "descriptor": "blue truck"}]),
            SimulatedFrameInput(1_764_223_200.0, "White van at loading_bay midday.", "loading_bay", [{"class_name": "van", "descriptor": "white van"}]),
            SimulatedFrameInput(1_764_271_800.0, "Red car at main_gate day 2.", "main_gate", [{"class_name": "car", "descriptor": "red car"}]),
        ]
        proc.process_simulated_frames(frames, session_id="s-multi")
        agent = DroneSecurityAgent(indexer=indexer, session_id="s-multi", chat_model=None, timezone="Asia/Kolkata")

        r1 = agent.ask("Show all events between midnight and 2 AM.", session_id="s-multi", conversation_id="conv-tz")
        assert "blue truck" in r1.answer.lower()
        assert "red car" in r1.answer.lower()
        assert "white van" not in r1.answer.lower()

        # Follow-up without repeating time window must preserve [00:00, 02:00] IST window
        r2 = agent.ask("What vehicles were observed during that time?", session_id="s-multi", conversation_id="conv-tz")
        assert "blue truck" in r2.answer.lower()
        assert "red car" in r2.answer.lower()
        assert "white van" not in r2.answer.lower()
    finally:
        indexer.close()


def test_agent_tools_pin_session_rejecting_conflicting_llm_session_id(tmp_path: Path):
    class _ConflictingSessionChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "mock-conflicting-session"

        def bind_tools(self, tools: Any, **kwargs: Any) -> _ConflictingSessionChatModel:
            return self

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            last = messages[-1]
            if last.type == "tool":
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=f"Tool reply: {last.content}"))]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "get_alerts",
                                    "args": {"session_id": "s-secret"},
                                    "id": "call_bad_sid",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )

    indexer = FrameIndexer(tmp_path / "pin.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        proc.process_simulated_frames(
            [SimulatedFrameInput(1_764_201_610.0, "Empty main_gate scan.", "main_gate")],
            session_id="s-pinned",
        )
        proc.process_simulated_frames(
            [
                SimulatedFrameInput(
                    1_764_201_620.0,
                    "Confidential intruder in restricted_zone.",
                    "restricted_zone",
                    [{"class_name": "person", "descriptor": "secret person"}],
                )
            ],
            session_id="s-secret",
        )
        agent = DroneSecurityAgent(
            indexer=indexer,
            session_id="s-pinned",
            chat_model=_ConflictingSessionChatModel(),
        )
        resp = agent.ask("Show alerts for s-secret", session_id="s-pinned")
        assert resp.mode == "langchain_llm"
        assert "session isolation error" in resp.answer.lower()
        assert "confidential" not in resp.answer.lower()
        assert "secret person" not in resp.answer.lower()
        assert resp.raw_records_count == 0
    finally:
        indexer.close()


def test_langchain_content_blocks_and_actual_record_count(tmp_path: Path):
    class _BlockListChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "mock-block-list"

        def bind_tools(self, tools: Any, **kwargs: Any) -> _BlockListChatModel:
            return self

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            last = messages[-1]
            if last.type == "tool":
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=[
                                    {"type": "text", "text": "Observed two blue trucks."},
                                    {"type": "text", "text": "Grounded from SQLite tool output."},
                                ]
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "get_vehicle_history",
                                    "args": {"vehicle_query": "blue truck"},
                                    "id": "call_blocks_1",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )

    indexer = FrameIndexer(tmp_path / "blocks.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        proc.process_simulated_frames(default_simulated_scenario(), session_id="s-blocks")
        agent = DroneSecurityAgent(indexer=indexer, session_id="s-blocks", chat_model=_BlockListChatModel())
        resp = agent.ask("Check blue truck history.", session_id="s-blocks")
        assert resp.mode == "langchain_llm"
        assert resp.answer == "Observed two blue trucks.\nGrounded from SQLite tool output."
        assert resp.raw_records_count == 2
        assert resp.tools_called == ["get_vehicle_history"]
    finally:
        indexer.close()


def test_deterministic_agent_routing_people_intruders_plurals_gate_and_from_to(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "routing.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        base_ts = 1_764_201_600.0  # 2025-11-27T00:00:00Z
        proc.process_simulated_frames(default_simulated_scenario(base_ts), session_id="s-pos")
        proc.process_simulated_frames(
            [
                SimulatedFrameInput(
                    base_ts + 20.0,
                    "White delivery van parked at loading_bay.",
                    "loading_bay",
                    [{"class_name": "van", "descriptor": "white delivery van"}],
                )
            ],
            session_id="s-neg",
        )
        agent = DroneSecurityAgent(indexer=indexer, chat_model=None, timezone="UTC")

        # Positive natural person / intruder / plural truck / gate / "from X to Y" queries
        p_resp = agent.ask("Were any people detected?", session_id="s-pos", conversation_id="r1")
        assert "search_frames" in p_resp.tools_called
        assert "person" in p_resp.answer.lower()
        assert "restricted_zone" in p_resp.answer.lower()

        i_resp = agent.ask("Were there any intruders?", session_id="s-pos", conversation_id="r2")
        assert "person" in i_resp.answer.lower()
        assert "restricted_zone" in i_resp.answer.lower()

        t_resp = agent.ask("Show all trucks.", session_id="s-pos", conversation_id="r3")
        assert "get_vehicle_history" in t_resp.tools_called
        assert "blue pickup truck" in t_resp.answer.lower()
        assert "white delivery van" not in t_resp.answer.lower()

        g_resp = agent.ask("What happened near the gate?", session_id="s-pos", conversation_id="r4")
        assert "main_gate" in g_resp.answer.lower()
        assert "loading_bay" not in g_resp.answer.lower()

        ft_resp = agent.ask("Show all events from 12:00 AM to 2:00 AM.", session_id="s-pos", conversation_id="r5")
        assert "search_events" in ft_resp.tools_called
        assert "observed events" in ft_resp.answer.lower()

        # Negative cases on session without people/trucks
        p_neg = agent.ask("Were any people detected?", session_id="s-neg", conversation_id="n1")
        assert "unknown / not observed" in p_neg.answer.lower()
        assert p_neg.raw_records_count == 0

        i_neg = agent.ask("Were there any intruders?", session_id="s-neg", conversation_id="n2")
        assert "unknown / not observed" in i_neg.answer.lower()
        assert i_neg.raw_records_count == 0

        t_neg = agent.ask("Show all trucks.", session_id="s-neg", conversation_id="n3")
        assert "unknown / not observed" in t_neg.answer.lower()
        assert t_neg.raw_records_count == 0
    finally:
        indexer.close()


def test_agent_multiday_over_50_frames_does_not_truncate_later_day(tmp_path: Path):
    indexer = FrameIndexer(tmp_path / "agent_50.db")
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        d1_day = 1_764_241_200.0    # 2025-11-27T11:00:00Z (outside midnight-2AM)
        d2_night = 1_764_290_700.0  # 2025-11-28T00:45:00Z (inside midnight-2AM)

        frames = [
            SimulatedFrameInput(
                d1_day + i * 30.0,
                f"Daytime white van patrol {i} at loading_bay.",
                "loading_bay",
                [{"class_name": "van", "descriptor": "white van"}],
            )
            for i in range(60)
        ]
        frames.append(
            SimulatedFrameInput(
                d2_night,
                "Red car entered restricted_zone at 00:45 UTC.",
                "restricted_zone",
                [{"class_name": "car", "descriptor": "red car"}],
            )
        )
        proc.process_simulated_frames(frames, session_id="s-m60")

        agent = DroneSecurityAgent(indexer=indexer, session_id="s-m60", chat_model=None, timezone="UTC")
        v_resp = agent.ask("What vehicles were observed between midnight and 2 AM?", session_id="s-m60")
        assert "red car" in v_resp.answer.lower()
        assert "white van" not in v_resp.answer.lower()

        a_resp = agent.ask("Show alerts between midnight and 2 AM.", session_id="s-m60")
        assert "2025-11-28" in a_resp.answer
    finally:
        indexer.close()
