# System Architecture

## Independent Module Layout (`src/drone_analyst/`)

All application modules are original implementations created specifically for the Drone Security Analyst Agent:

- **`vision/detector.py`**: `VisualDetection`, `ObjectDetector` ABC, `ColorShapeDetector` (OpenCV HSV + contour fill-ratio detector), and lazy-loaded optional `UltralyticsDetector`.
- **`vision/tracker.py`**: `compute_iou`, `TrackedObject`, `MultiObjectTracker` ABC, and `IoUCentroidTracker` (weighted IoU + centroid distance greedy matching with trajectory history and missed-frame expiry).
- **`vision/spatial.py`**: `point_in_polygon` (ray casting), `signed_line_side`, `ZoneDefinition`, `PerimeterLine`, `SpatialTransition`, and timestamp-driven `SpatialMonitor` (with `active_zones()` for continuous occupied-zone tracking).
- **`video_processor.py`**: `DroneVideoProcessor` (OpenCV video pipeline + simulated patrol ingestion, preserving continuous occupied `frame.zone` membership without fabricating zones) and `save_uploaded_video_safely` (extension, empty, and 100 MB size validation).
- **`telemetry.py`**: Waypoint patrol simulation (`simulate_telemetry_stream`) and `bisect_left` nearest-timestamp association (`associate_telemetry`).
- **`vlm.py`**: `GeminiVLMClient` and `OpenAIVLMClient` (20s timeouts, plain/prose-fenced/inline JSON parsing) + `UnavailableVLMClient` fallback.
- **`tracking_service.py`**: `CrossFrameEntityLinker` separating `confirmed_track` vs. `probable_match` while enforcing same-frame rejection (`mem.last_frame_key == frame_key` or `gap <= 0`).
- **`alert_engine.py`**: `SecurityAlertEngine` and `ZoneInfo`-aware `is_restricted_hour`, unifying `SpatialMonitor` `dwell`/`zone_exit` state with frame-level loitering tracking to prevent duplicate alerts per incident.
- **`indexer.py`**: Thread-safe (`threading.RLock()`) SQLite WAL + FTS5 persistence (`persist_session_batch`, tokenized `get_vehicle_history`, SQL-level `time_windows`/`start_ts`/`end_ts` filtering before `LIMIT`/`OFFSET`, and full-session `MIN`/`MAX` stats).
- **`summarizer.py`**: `build_session_summary` anchored to SQLite aggregates and alerts.
- **`agent.py`**: `DroneSecurityAgent` using `langchain.agents.create_agent`, 6 session-pinned `@tool` wrappers (rejecting conflicting `session_id` arguments), normalized string/block-list `AIMessage` parsing, actual tool `raw_records_count`, `(conversation_id, session_id)`-isolated `ConversationContext`, and structured person/vehicle/time-window (`between`/`from ... to`) fallback routing (`llm_error_fallback`).
- **`api.py` & `dashboard/app.py` & `cli.py`**: FastAPI service (with `ROOT` path confinement on `/api/v1/process-video`, streaming multipart `/api/v1/upload-video` with 100 MB limit, and 404 session validation on `/agent/ask` & `/summary`), Streamlit UI (with dynamic VLM provider selection, live readiness status, frame thumbnail previews, and `finally` temp cleanup), and `drone-analyst` CLI.

---

## Data Flow

1. **Ingest**: Video frames are decoded via OpenCV (`timestamp = base_timestamp + frame_number / fps`) or loaded from `SimulatedFrameInput`.
2. **Detect & Track**: `ColorShapeDetector` -> `IoUCentroidTracker` -> `SpatialMonitor.evaluate(tracks, timestamp=frame_ts)`.
3. **Telemetry & VLM**: `associate_telemetry()` attaches nearest telemetry within tolerance; `VLMClient.describe_frame()` captions frames when enabled/available or records `vlm_status="unavailable"` with factual CV-only descriptions.
4. **Link & Alert**: `CrossFrameEntityLinker` assigns `confirmed_track` / `probable_match` / `unlinked`; `SecurityAlertEngine.evaluate_frame()` emits `object_observed` + transition `SecurityEvent`s and deduplicated `SecurityAlert`s.
5. **Persist & Query**: `FrameIndexer.persist_session_batch()` commits atomically under `RLock` to SQLite + `frames_fts`.

---

## Agent Tools (`src/drone_analyst/agent.py`)

| Tool | Purpose | Backing Store Method |
| :--- | :--- | :--- |
| `search_frames` | FTS5 + object/zone/event/time-range search | `FrameIndexer.search_frames` |
| `search_events` | Filter `object_observed` & spatial transitions | `FrameIndexer.search_events` |
| `get_telemetry` | Retrieve GPS/altitude/zone/flight status | `FrameIndexer.get_telemetry` |
| `get_vehicle_history` | Tokenized vehicle lookup + match evidence | `FrameIndexer.get_vehicle_history` |
| `get_alerts` | List deterministic security alerts | `FrameIndexer.get_alerts` |
| `summarize_session` | Grounded one-sentence & one-paragraph summary | `build_session_summary` |
