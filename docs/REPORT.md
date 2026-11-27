# Technical Project Report — FlytBase Drone Security Analyst Agent

## 1. Problem Understanding
Autonomous patrol drones generate continuous aerial video and flight telemetry. Security operators require automated situational awareness: frame-level object and activity understanding, correlation with drone telemetry, deterministic low-noise alerts, persistent search, and grounded natural-language Q&A.

## 2. Independent Architecture & Code Provenance
The application is implemented independently under `src/drone_analyst/` with zero copied code from external assignment repositories or third-party analytics apps. Standard PyPI libraries (OpenCV, FastAPI, Pydantic, LangChain, Streamlit, Google GenAI / OpenAI SDKs) are used purely as dependencies (see [NOTICE.md](../NOTICE.md)).

## 3. Assumptions
- Frame timestamps and telemetry samples share a synchronized UTC epoch clock; `associate_telemetry()` rejects matches beyond `max_association_delta_seconds` (`5.0s`) rather than fabricating stale positions.
- Restricted-hours windows convert UTC timestamps into a configurable `ZoneInfo` timezone (`restricted_hours.timezone`, supporting midnight wrap-around).
- Continuous physical identity is asserted (`confirmed_track`, `confidence=1.0`) only for uninterrupted `IoUCentroidTracker` IDs; cross-gap re-observations are labeled `probable_match` (`confidence <= 0.90`) with explicit evidence, and simultaneous objects in the same frame are never merged.

## 4. Design Decisions
- **Custom Vision Core (`vision/`)**: Built `ColorShapeDetector`, `IoUCentroidTracker` (IoU + distance scoring), and timestamp-driven `SpatialMonitor` (eliminating wall-clock `monotonic()` bugs on recorded video).
- **Deterministic Alert Authority**: `SecurityAlertEngine` evaluates verifiable rules and suppresses duplicate spam via `dedup_key` cooldowns; the LLM never triggers alerts autonomously.
- **Thread-Safe SQLite WAL + FTS5**: `FrameIndexer` serializes access via `threading.RLock()` and executes atomic batch commits (`persist_session_batch`), delivering single-digit to ~10ms queries without external vector-DB infrastructure.

## 5. VLM Choice & Justification
- **Cloud VLM**: `gemini-2.5-flash` (`GeminiVLMClient`) or `gpt-4o-mini` (`OpenAIVLMClient`) with 20s HTTP timeouts and structured JSON parsing.
- **Honest Offline Fallback**: When keys are missing or APIs fail, `vlm_status="unavailable"` is logged alongside factual CV observations—never fabricated VLM output.

## 6. Agent & Context Architecture
- Uses `langchain.agents.create_agent` with 6 `@tool` wrappers querying `FrameIndexer`.
- `ConversationContext` is keyed by `(conversation_id, session_id)` to prevent cross-session leakage, and `_ask_langchain()` catches provider timeouts/errors to degrade transparently (`mode="llm_error_fallback"`).

## 7. Frame Indexing Implementation
- Normalized SQLite tables (`sessions`, `frames`, `frame_objects`, `events`, `alerts`) plus `frames_fts` (`FTS5`).
- Tokenized `get_vehicle_history()` matching ensures `"blue truck"` matches `"blue pickup truck"`; `get_session_stats()` computes exact SQL `MIN(timestamp)`/`MAX(timestamp)` across arbitrarily long sessions.

## 8. Experiments & Results
- **Automated Verification**: `ruff check src tests scripts` passed (`0` errors); `26/26` `pytest` tests passed (`14.67s`), including 6-thread FastAPI/SQLite concurrency, cross-session isolation, same-frame rejection, `_EntityMemory.observations` counting, tracker-flicker vs. distinct-vehicle repeated-entry tests, multi-day `Asia/Kolkata` follow-up time windows, `>500`-frame summaries, multipart video upload (`200`/`400`/`413`), `404` session checks, path-traversal `403` rejection, mocked `OpenAIVLMClient` + fenced JSON parsing, and LLM timeout fallback.
- **Separated Throughput**: Synthetic 1,000-frame DB ingestion reached `758.12 frames/s` (`1.3191s`, `23.055 ms` FTS5 query). Live cloud VLM/LLM latency was **not** benchmarked due to absent API keys.

## 9. AI-Assisted Development Disclosure
See [AI_USAGE.md](AI_USAGE.md) for details of AI assistance and independent audit/verification.

## 10. Limitations & Future Improvements
- **Limitations**: `ColorShapeDetector` handles synthetic color-coded scenes (`patrol_demo.mp4`), not real aerial video; live VLM/LLM calls and real drone hardware telemetry remain untested in this offline environment.
- **Future Improvements**: Gate cloud VLM calls using `IoUCentroidTracker` entry/motion triggers, integrate live FlytBase/MAVLink telemetry, and benchmark real aerial datasets with live API keys.
