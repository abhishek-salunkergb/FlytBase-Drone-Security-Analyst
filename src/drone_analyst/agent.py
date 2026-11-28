"""LangChain security analyst agent with SQLite-backed tools and isolated session context.

Uses `langchain.agents.create_agent` when a `BaseChatModel` (Gemini, OpenAI, or
an injected mock chat model in tests) is provided. Conversation state is strictly
scoped by `(conversation_id, session_id)` so switching patrol sessions never leaks
zones, objects, or time windows. Natural-language time-window parsing respects the
configured `ZoneInfo` timezone and multi-day sessions, and preserves active
time-window context across follow-up queries.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from drone_analyst.config import load_security_config
from drone_analyst.indexer import FrameIndexer
from drone_analyst.summarizer import build_session_summary

_SYSTEM_PROMPT = """You are the FlytBase Drone Security Analyst Agent.
You must answer user questions strictly from the indexed database records returned by your tools.
Never invent frames, vehicles, timestamps, or alerts that do not appear in tool outputs.
Always distinguish clearly between:
1. Observed facts (confirmed continuous tracker IDs or direct frame/alert records)
2. Probable matches (cross-frame associations with confidence < 1.0 and supporting evidence)
3. Unknown / not observed information (when records are missing or unconfirmed)."""


@dataclass(slots=True)
class ConversationContext:
    """Tracks multi-turn state strictly within a single (conversation_id, session_id)."""

    session_id: str | None = None
    last_zone: str | None = None
    last_object: str | None = None
    last_time_window: list[tuple[float, float]] | None = None
    history: list[tuple[str, str]] = field(default_factory=list)


@dataclass(slots=True)
class AgentResponse:
    """Structured response returned by `DroneSecurityAgent.ask`."""

    answer: str
    mode: str  # "langchain_llm", "deterministic_tool_fallback", or "llm_error_fallback"
    tools_called: list[str]
    session_id: str | None
    raw_records_count: int = 0
    error: str | None = None


def _resolve_pinned_session(
    requested_session_id: str,
    pinned_session_id: str | None,
) -> tuple[str | None, str | None]:
    """Enforce active session pinning; reject conflicting session_id tool arguments."""
    req = requested_session_id.strip()
    if pinned_session_id:
        if req and req != pinned_session_id:
            return None, json.dumps(
                {
                    "error": (
                        f"Session isolation error: active session is pinned to "
                        f"'{pinned_session_id}'; cannot query '{req}'."
                    )
                }
            )
        return pinned_session_id, None
    return (req or None), None


def _normalize_time_windows(
    time_windows: list[list[float]] | None,
) -> list[tuple[float, float]] | None:
    if not time_windows:
        return None
    normalized: list[tuple[float, float]] = []
    for item in time_windows:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            normalized.append((float(item[0]), float(item[1])))
    return normalized or None


def build_security_tools(indexer: FrameIndexer, default_session_id: str | None = None):
    """Build LangChain `@tool` functions bound to `FrameIndexer` and pinned to `default_session_id`."""

    @tool
    def search_frames(
        query: str = "",
        obj: str = "",
        zone: str = "",
        event_type: str = "",
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[list[float]] | None = None,
        session_id: str = "",
        limit: int = 20,
    ) -> str:
        """Search indexed drone frames by FTS5 text query, object class/descriptor, zone, event_type, time range/windows, or pinned session_id."""
        sid, err = _resolve_pinned_session(session_id, default_session_id)
        if err:
            return err
        rows = indexer.search_frames(
            query=query or None,
            obj=obj or None,
            zone=zone or None,
            event_type=event_type or None,
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=_normalize_time_windows(time_windows),
            session_id=sid,
            limit=limit,
        )
        return json.dumps(
            [
                {
                    "frame_id": r.frame_id,
                    "session_id": r.session_id,
                    "timestamp": r.timestamp,
                    "timestamp_iso": r.timestamp_iso,
                    "zone": r.zone,
                    "vlm_status": r.vlm_status,
                    "description": r.description,
                    "objects": [o.model_dump() for o in r.detected_objects],
                    "event_refs": r.event_refs,
                }
                for r in rows
            ]
        )

    @tool
    def search_events(
        event_type: str = "",
        zone: str = "",
        object_query: str = "",
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[list[float]] | None = None,
        session_id: str = "",
        limit: int = 50,
    ) -> str:
        """Search indexed security/analytics events by event_type, zone, object_query, time range/windows, or pinned session_id."""
        sid, err = _resolve_pinned_session(session_id, default_session_id)
        if err:
            return err
        rows = indexer.search_events(
            event_type=event_type or None,
            zone=zone or None,
            object_query=object_query or None,
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=_normalize_time_windows(time_windows),
            session_id=sid,
            limit=limit,
        )
        return json.dumps([e.model_dump() for e in rows])

    @tool
    def get_telemetry(
        zone: str = "",
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[list[float]] | None = None,
        session_id: str = "",
        limit: int = 50,
    ) -> str:
        """Retrieve drone telemetry records (GPS lat/lon, altitude, flight status, zone) associated with frames."""
        sid, err = _resolve_pinned_session(session_id, default_session_id)
        if err:
            return err
        rows = indexer.get_telemetry(
            session_id=sid,
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=_normalize_time_windows(time_windows),
            zone=zone or None,
            limit=limit,
        )
        return json.dumps(rows)

    @tool
    def get_vehicle_history(
        vehicle_query: str = "",
        zone: str = "",
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[list[float]] | None = None,
        session_id: str = "",
        limit: int = 200,
    ) -> str:
        """Retrieve vehicle observations across frames, including confirmed track IDs and probable re-identification evidence."""
        sid, err = _resolve_pinned_session(session_id, default_session_id)
        if err:
            return err
        rows = indexer.get_vehicle_history(
            vehicle_query=vehicle_query or None,
            session_id=sid,
            zone=zone or None,
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=_normalize_time_windows(time_windows),
            limit=limit,
        )
        return json.dumps(rows)

    @tool
    def get_alerts(
        severity: str = "",
        rule_name: str = "",
        zone: str = "",
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[list[float]] | None = None,
        session_id: str = "",
        limit: int = 50,
    ) -> str:
        """Retrieve deterministic security alerts triggered for the pinned session."""
        sid, err = _resolve_pinned_session(session_id, default_session_id)
        if err:
            return err
        rows = indexer.get_alerts(
            session_id=sid,
            severity=severity or None,
            rule_name=rule_name or None,
            zone=zone or None,
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=_normalize_time_windows(time_windows),
            limit=limit,
        )
        return json.dumps([a.model_dump() for a in rows])

    @tool
    def summarize_session(session_id: str = "") -> str:
        """Generate a grounded one-sentence and one-paragraph summary of the pinned patrol session."""
        sid, err = _resolve_pinned_session(session_id, default_session_id)
        if err:
            return err
        if not sid:
            sessions = indexer.list_sessions()
            if not sessions:
                return json.dumps({"error": "No sessions indexed yet."})
            sid = sessions[0]["session_id"]
        return build_session_summary(indexer, sid).model_dump_json()

    return [
        search_frames,
        search_events,
        get_telemetry,
        get_vehicle_history,
        get_alerts,
        summarize_session,
    ]


def _build_chat_model(provider: str | None = None, model: str | None = None) -> BaseChatModel | None:
    chosen = (provider or os.getenv("LLM_PROVIDER", "none")).strip().lower()
    if chosen in {"", "none", "off", "disabled"}:
        return None
    if chosen == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        if not key.strip():
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or os.getenv("LLM_MODEL", "gemini-2.5-flash"),
            google_api_key=key.strip(),
            temperature=0,
            timeout=20.0,
        )
    if chosen == "openai":
        key = os.getenv("OPENAI_API_KEY") or ""
        if not key.strip():
            return None
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model or os.getenv("LLM_MODEL", "gpt-4o-mini"),
            api_key=key.strip(),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            temperature=0,
            timeout=20.0,
        )
    return None


def _parse_hour_minute(hour_str: str, min_str: str | None, ampm: str | None) -> tuple[int, int]:
    if hour_str == "midnight":
        return 0, 0
    if hour_str == "noon":
        return 12, 0
    h = int(hour_str)
    m = int(min_str) if min_str else 0
    if ampm:
        ap = ampm.lower()
        h = h % 12
        if ap == "pm":
            h += 12
    return h, m


def _extract_time_window_from_question(
    question: str,
    frames_in_session: list[Any],
    tz_name: str = "UTC",
) -> list[tuple[float, float]] | None:
    """Parse natural-language time windows ('between X and Y', 'from X to Y') in local timezone."""
    q = question.lower()
    m = re.search(
        r"\b(between|from)\s+"
        r"(midnight|noon|\d{1,2})(?::(\d{2}))?\s*(am|pm)?"
        r"\s+(?:and|to|-)\s+"
        r"(midnight|noon|\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
        q,
    )
    if not m:
        return None

    prep = m.group(1)
    has_explicit_unit = any(
        [
            m.group(2) in {"midnight", "noon"},
            m.group(5) in {"midnight", "noon"},
            m.group(3) is not None,
            m.group(6) is not None,
            m.group(4) is not None,
            m.group(7) is not None,
        ]
    )
    if prep == "from" and not has_explicit_unit:
        return None

    sh, sm = _parse_hour_minute(m.group(2), m.group(3), m.group(4))
    eh, em = _parse_hour_minute(m.group(5), m.group(6), m.group(7))
    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 23 and 0 <= em <= 59):
        return None

    if not frames_in_session:
        return None

    tz = ZoneInfo(tz_name)
    date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if date_match:
        target_dates = [datetime.strptime(date_match.group(1), "%Y-%m-%d").date()]
    else:
        seen_dates = sorted({datetime.fromtimestamp(f.timestamp, tz=tz).date() for f in frames_in_session})
        target_dates = seen_dates

    windows: list[tuple[float, float]] = []
    start_offset = timedelta(hours=sh, minutes=sm)
    end_offset = timedelta(hours=eh, minutes=em)
    if end_offset <= start_offset:
        end_offset += timedelta(days=1)

    for d in target_dates:
        day_start = datetime(d.year, d.month, d.day, tzinfo=tz)
        windows.append(((day_start + start_offset).timestamp(), (day_start + end_offset).timestamp()))
    return windows


def _extract_message_text(content: Any) -> str:
    """Normalize LangChain AIMessage / ToolMessage content across string and block-list formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict):
                text_val = item.get("text")
                if text_val:
                    parts.append(str(text_val))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _count_tool_records(out_messages: list[Any]) -> int:
    """Count total returned database records across ToolMessage payloads."""
    total = 0
    for msg in out_messages:
        if getattr(msg, "type", None) != "tool":
            continue
        raw = _extract_message_text(getattr(msg, "content", ""))
        if not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            total += len(parsed)
        elif isinstance(parsed, dict) and "error" not in parsed:
            total += 1
    return total


def _in_windows(ts: float, windows: list[tuple[float, float]] | None) -> bool:
    if not windows:
        return True
    return any(start <= ts <= end for start, end in windows)


_KNOWN_DEFAULT_ZONES = (
    "main_gate_restricted",
    "main_gate",
    "restricted_zone",
    "perimeter_north",
    "loading_bay",
    "hover_monitoring",
)
_VEHICLE_CANONICAL_MAP = {
    "trucks": "truck",
    "truck": "truck",
    "pickup trucks": "pickup truck",
    "pickup truck": "pickup truck",
    "cars": "car",
    "car": "car",
    "vans": "van",
    "van": "van",
    "forklifts": "forklift",
    "forklift": "forklift",
    "vehicles": "vehicle",
    "vehicle": "vehicle",
}
_FTS_STOPWORDS = {
    "what", "when", "where", "who", "whom", "whose", "which", "how",
    "were", "was", "are", "is", "did", "does", "do", "has", "have", "had",
    "been", "can", "could", "would", "should", "there", "any", "all",
    "some", "the", "and", "for", "with", "near", "from", "into", "onto",
    "show", "tell", "list", "give", "find", "about", "seen", "detected",
    "observed", "found", "logged", "recorded", "today", "session", "patrol",
}


def _extract_zone_from_question(q: str, session_frames: list[Any]) -> str | None:
    candidate_zones = sorted(
        {*_KNOWN_DEFAULT_ZONES, *(str(f.zone) for f in session_frames if getattr(f, "zone", None))},
        key=len,
        reverse=True,
    )
    for z in candidate_zones:
        pattern = r"\b" + re.escape(z).replace("_", r"[_\s]") + r"\b"
        if re.search(pattern, q):
            return z
    if re.search(r"\b(?:loading\s+dock|dock)\b", q):
        return "loading_bay"
    if re.search(r"\bnorth\s+perimeter\b", q):
        return "perimeter_north"
    if re.search(r"\bgate\b", q):
        gate_zones = [z for z in candidate_zones if "gate" in z.lower()]
        return gate_zones[0] if len(gate_zones) == 1 else "gate"
    return None


class DroneSecurityAgent:
    """Session-aware LangChain agent for querying indexed drone security activity."""

    def __init__(
        self,
        indexer: FrameIndexer,
        session_id: str | None = None,
        chat_model: BaseChatModel | None = None,
        timezone: str | None = None,
    ) -> None:
        self.indexer = indexer
        self.chat_model = chat_model if chat_model is not None else _build_chat_model()
        self.timezone = timezone or load_security_config().restricted_hours_timezone
        self.conversations: dict[tuple[str, str], ConversationContext] = {}
        self.default_session_id = session_id

    def _resolve_session_id(self, session_id: str | None) -> str | None:
        if session_id:
            return session_id
        if self.default_session_id:
            return self.default_session_id
        sessions = self.indexer.list_sessions()
        return sessions[0]["session_id"] if sessions else None

    def _get_context(self, conversation_id: str, session_id: str | None) -> ConversationContext:
        resolved_sid = self._resolve_session_id(session_id)
        key = (conversation_id, resolved_sid or "__none__")
        return self.conversations.setdefault(
            key,
            ConversationContext(session_id=resolved_sid),
        )

    def ask(
        self,
        question: str,
        session_id: str | None = None,
        conversation_id: str = "default",
    ) -> AgentResponse:
        """Answer a security analyst query with isolated multi-turn context and real tool calls."""
        ctx = self._get_context(conversation_id, session_id)
        tools = build_security_tools(self.indexer, default_session_id=ctx.session_id)

        if self.chat_model is not None:
            return self._ask_langchain(question, ctx, tools)
        return self._ask_deterministic_tools(question, ctx, tools)

    def _ask_langchain(
        self, question: str, ctx: ConversationContext, tools: list[Any]
    ) -> AgentResponse:
        agent_graph = create_agent(
            model=self.chat_model,  # type: ignore[arg-type]
            tools=tools,
            system_prompt=_SYSTEM_PROMPT,
        )
        messages: list[Any] = []
        for user_q, bot_a in ctx.history[-6:]:
            messages.append(HumanMessage(content=user_q))
            messages.append(AIMessage(content=bot_a))
        session_note = f"[Active session_id: {ctx.session_id}] " if ctx.session_id else ""
        messages.append(HumanMessage(content=f"{session_note}{question}"))

        try:
            result = agent_graph.invoke({"messages": messages})
        except Exception as exc:
            fallback = self._ask_deterministic_tools(question, ctx, tools)
            return AgentResponse(
                answer=(
                    f"[LLM provider error: {exc}. Grounded deterministic tool fallback:]\n\n"
                    f"{fallback.answer}"
                ),
                mode="llm_error_fallback",
                tools_called=fallback.tools_called,
                session_id=ctx.session_id,
                raw_records_count=fallback.raw_records_count,
                error=str(exc),
            )

        out_messages = result.get("messages", [])
        tools_called: list[str] = []
        for msg in out_messages:
            tc = getattr(msg, "tool_calls", None) or []
            for call in tc:
                name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
                if name:
                    tools_called.append(str(name))
        final_text = (
            _extract_message_text(getattr(out_messages[-1], "content", ""))
            if out_messages
            else ""
        )
        records_count = _count_tool_records(out_messages)
        ctx.history.append((question, final_text))
        return AgentResponse(
            answer=final_text,
            mode="langchain_llm",
            tools_called=tools_called,
            session_id=ctx.session_id,
            raw_records_count=records_count,
        )

    def _ask_deterministic_tools(
        self, question: str, ctx: ConversationContext, tools: list[Any]
    ) -> AgentResponse:
        tool_map = {t.name: t for t in tools}
        q = question.lower()
        sid = ctx.session_id or ""
        tools_called: list[str] = []

        session_frames = self.indexer.search_frames(session_id=sid or None, limit=5000)
        zone = _extract_zone_from_question(q, session_frames)
        if zone:
            ctx.last_zone = zone
        elif any(p in q for p in ("there", "that zone", "same area", "same gate")):
            zone = ctx.last_zone

        veh_match = re.search(
            r"\b((?:blue|red|white|black|silver|gray|grey)\s+)?"
            r"(pickup trucks?|trucks?|cars?|vans?|forklifts?|vehicles?)\b",
            q,
        )
        person_match = re.search(
            r"\b(people|persons?|pedestrians?|workers?|intruders?|individuals?|guards?|men|women|anyone|someone)\b",
            q,
        )
        obj_query: str | None = None
        if veh_match:
            color = veh_match.group(1) or ""
            noun = _VEHICLE_CANONICAL_MAP.get(veh_match.group(2), veh_match.group(2))
            obj_query = f"{color}{noun}".strip()
            ctx.last_object = obj_query
        elif person_match:
            ctx.last_object = "person"
        elif any(
            p in q
            for p in ("it", "that truck", "that vehicle", "that car", "again", "more than once", "they", "them")
        ):
            obj_query = ctx.last_object

        parsed_windows = _extract_time_window_from_question(q, session_frames, tz_name=self.timezone)
        if parsed_windows is not None:
            ctx.last_time_window = parsed_windows
            time_windows: list[tuple[float, float]] | None = parsed_windows
        elif any(p in q for p in ("all day", "entire session", "full session", "overall", "today's security activity")):
            ctx.last_time_window = None
            time_windows = None
        else:
            time_windows = ctx.last_time_window

        win_list = [[s, e] for s, e in time_windows] if time_windows else None
        win_start = min(s for s, _ in time_windows) if time_windows else None
        win_end = max(e for _, e in time_windows) if time_windows else None

        if any(k in q for k in ("summarize", "summary", "overview", "today's security activity")):
            raw = tool_map["summarize_session"].invoke({"session_id": sid})
            tools_called.append("summarize_session")
            data = json.loads(raw)
            alerts_raw = tool_map["get_alerts"].invoke({"session_id": sid, "limit": 200})
            tools_called.append("get_alerts")
            alerts = json.loads(alerts_raw)
            if "error" in data:
                answer = f"Unknown / Not Observed: {data['error']}"
            else:
                answer = (
                    f"**Observed Summary:** {data['one_paragraph']}\n\n"
                    f"- **Alerts triggered:** {len(alerts)}"
                )
            ctx.history.append((question, answer))
            return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, len(alerts))

        is_person_query = bool(person_match) or (obj_query == "person")
        is_vehicle_query = any(
            k in q
            for k in ("vehicle", "truck", "car", "van", "forklift", "entered", "more than once", "again")
        ) or (
            bool(obj_query) and any(v in (obj_query or "") for v in ("truck", "car", "van", "forklift", "vehicle"))
        )

        if any(k in q for k in ("alert", "alerts", "loiter", "near miss", "near-miss", "restricted hours", "restricted-hours")) or (
            "restricted" in q and not is_person_query and not is_vehicle_query
        ):
            raw = tool_map["get_alerts"].invoke(
                {
                    "zone": zone or "",
                    "time_windows": win_list,
                    "session_id": sid,
                    "limit": 200,
                }
            )
            tools_called.append("get_alerts")
            alerts = [a for a in json.loads(raw) if _in_windows(a["timestamp"], time_windows)]
            if not alerts:
                answer = "Observed Facts: No security alerts matched that query in the indexed records."
            else:
                lines = [
                    f"- [{a['severity'].upper()}] {a['title']} ({a['timestamp_iso']}) — {a['description']}"
                    for a in alerts
                ]
                answer = "**Observed Alerts:**\n" + "\n".join(lines)
            ctx.history.append((question, answer))
            return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, len(alerts))

        if any(k in q for k in ("telemetry", "altitude", "gps", "lat", "lon", "flight status")):
            raw = tool_map["get_telemetry"].invoke(
                {
                    "zone": zone or "",
                    "start_ts": win_start,
                    "end_ts": win_end,
                    "time_windows": win_list,
                    "session_id": sid,
                    "limit": 200,
                }
            )
            tools_called.append("get_telemetry")
            rows = [r for r in json.loads(raw) if _in_windows(r["timestamp"], time_windows)]
            if not rows:
                answer = "Unknown / Not Observed: No telemetry samples found for the requested scope."
            else:
                lines = [
                    f"- {r['timestamp_iso']} | zone={r['zone']} | ({r['lat']}, {r['lon']}) | alt={r['altitude_m']}m | {r['flight_status']}"
                    for r in rows[:15]
                ]
                answer = f"**Observed Telemetry ({len(rows)} samples):**\n" + "\n".join(lines)
            ctx.history.append((question, answer))
            return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, len(rows))

        if is_vehicle_query:
            v_query = "" if (obj_query in {"vehicle", "vehicles"} or not obj_query) else obj_query
            raw = tool_map["get_vehicle_history"].invoke(
                {
                    "vehicle_query": v_query,
                    "zone": zone or "",
                    "time_windows": win_list,
                    "session_id": sid,
                    "limit": 200,
                }
            )
            tools_called.append("get_vehicle_history")
            rows = [r for r in json.loads(raw) if _in_windows(r["timestamp"], time_windows)]
            if not rows:
                answer = (
                    f"Unknown / Not Observed: No vehicle observations matching "
                    f"'{v_query or 'any vehicle'}' were found in indexed records."
                )
            else:
                confirmed = [r for r in rows if r["match_type"] == "confirmed_track"]
                probable = [r for r in rows if r["match_type"] == "probable_match"]
                unlinked = [r for r in rows if r["match_type"] == "unlinked"]
                lines = [
                    f"- {r['timestamp_iso']} | zone={r['zone']} | {r['descriptor'] or r['class_name']} | "
                    f"match={r['match_type']} (id={r['probable_match_id']}, conf={r['match_confidence']})"
                    for r in rows
                ]
                note = (
                    f"Probable Matches: {len(probable)} observation(s) linked by descriptor/zone evidence "
                    f"(not confirmed identical physical object without continuous tracker ID)."
                    if probable
                    else "Probable Matches: None."
                )
                answer = (
                    f"**Observed Facts ({len(rows)} vehicle observation(s), "
                    f"{len(confirmed)} confirmed track, {len(unlinked)} initial unlinked):**\n"
                    + "\n".join(lines)
                    + f"\n\n**{note}**"
                )
            ctx.history.append((question, answer))
            return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, len(rows))

        if is_person_query:
            raw_frames = tool_map["search_frames"].invoke(
                {
                    "obj": "person",
                    "zone": zone or "",
                    "time_windows": win_list,
                    "session_id": sid,
                    "limit": 200,
                }
            )
            tools_called.append("search_frames")
            frames = [f for f in json.loads(raw_frames) if _in_windows(f["timestamp"], time_windows)]

            raw_events = tool_map["search_events"].invoke(
                {
                    "object_query": "person",
                    "zone": zone or "",
                    "time_windows": win_list,
                    "session_id": sid,
                    "limit": 200,
                }
            )
            tools_called.append("search_events")
            events = [e for e in json.loads(raw_events) if _in_windows(e["timestamp"], time_windows)]

            alerts: list[dict[str, Any]] = []
            if any(w in q for w in ("intruder", "unauthorized", "trespass", "restricted")):
                raw_alerts = tool_map["get_alerts"].invoke(
                    {"zone": zone or "", "time_windows": win_list, "session_id": sid, "limit": 200}
                )
                tools_called.append("get_alerts")
                alerts = [a for a in json.loads(raw_alerts) if _in_windows(a["timestamp"], time_windows)]

            if not frames and not events and not alerts:
                answer = "Unknown / Not Observed: No person detections or intruder alerts matched that query in indexed records."
            else:
                fr_lines = [
                    f"- {f['timestamp_iso']} | zone={f['zone']} ({f['vlm_status']}): {f['description']}"
                    for f in frames[:15]
                ]
                parts = [f"**Observed Person Detections ({len(frames)} frame(s), {len(events)} event(s)):**"]
                parts.extend(fr_lines or ["- No frame rows returned."])
                if alerts:
                    parts.append(f"\n**Related Security Alerts ({len(alerts)}):**")
                    parts.extend(
                        f"- [{a['severity'].upper()}] {a['title']} ({a['timestamp_iso']}) — {a['description']}"
                        for a in alerts[:10]
                    )
                elif any(w in q for w in ("intruder", "unauthorized", "trespass")):
                    parts.append(
                        "\n**Note:** Detections record `person` observations from indexed frames; "
                        "no separate security alerts classified them as intruders."
                    )
                answer = "\n".join(parts)
            total = len(frames) + len(events) + len(alerts)
            ctx.history.append((question, answer))
            return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, total)

        if time_windows or "event" in q or "happened" in q or zone:
            ev_args: dict[str, Any] = {
                "zone": zone or "",
                "start_ts": win_start,
                "end_ts": win_end,
                "time_windows": win_list,
                "session_id": sid,
                "limit": 200,
            }
            raw_events = tool_map["search_events"].invoke(ev_args)
            tools_called.append("search_events")
            events = [e for e in json.loads(raw_events) if _in_windows(e["timestamp"], time_windows)]

            fr_args: dict[str, Any] = {
                "zone": zone or "",
                "start_ts": win_start,
                "end_ts": win_end,
                "time_windows": win_list,
                "session_id": sid,
                "limit": 200,
            }
            raw_frames = tool_map["search_frames"].invoke(fr_args)
            tools_called.append("search_frames")
            frames = [f for f in json.loads(raw_frames) if _in_windows(f["timestamp"], time_windows)]

            if not events and not frames:
                answer = "Unknown / Not Observed: No events or frames matched the requested zone/time window."
            else:
                ev_lines = [
                    f"- {e['timestamp_iso']} | [{e['event_type']}] {e['zone']}: {e['message']}"
                    for e in events[:15]
                ]
                fr_lines = [
                    f"- {f['timestamp_iso']} | {f['zone']} ({f['vlm_status']}): {f['description']}"
                    for f in frames[:10]
                ]
                answer = (
                    f"**Observed Events ({len(events)}):**\n"
                    + ("\n".join(ev_lines) if ev_lines else "- None")
                    + f"\n\n**Matching Frames ({len(frames)}):**\n"
                    + ("\n".join(fr_lines) if fr_lines else "- None")
                )
            ctx.history.append((question, answer))
            return AgentResponse(
                answer, "deterministic_tool_fallback", tools_called, ctx.session_id, len(events) + len(frames)
            )

        keywords = " ".join(
            w
            for w in re.findall(r"[A-Za-z0-9_]+", q)
            if len(w) > 2 and w not in _FTS_STOPWORDS
        )
        if not keywords:
            answer = "Unknown / Not Observed: No searchable objects, zones, or keywords were identified in your query."
            ctx.history.append((question, answer))
            return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, 0)

        raw_frames = tool_map["search_frames"].invoke(
            {"query": keywords, "time_windows": win_list, "session_id": sid, "limit": 200}
        )
        tools_called.append("search_frames")
        frames = json.loads(raw_frames)
        if not frames:
            answer = "Unknown / Not Observed: No indexed frames matched your query."
        else:
            lines = [f"- {f['timestamp_iso']} | {f['zone']}: {f['description']}" for f in frames[:10]]
            answer = f"**Observed Frames ({len(frames)}):**\n" + "\n".join(lines)
        ctx.history.append((question, answer))
        return AgentResponse(answer, "deterministic_tool_fallback", tools_called, ctx.session_id, len(frames))
