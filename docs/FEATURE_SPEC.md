# Feature Specification — Drone Security Analyst Agent

## Property-Owner Value Proposition

Property owners and security teams operating patrol drones need automated situational awareness rather than hours of raw footage:
1. **Verifiable, deduplicated security alerts** (restricted-zone intrusion, loitering, configurable-timezone after-hours activity, repeated vehicle entries, perimeter crossings, and proximity near-misses) triggered by deterministic rules.
2. **Searchable patrol memory** correlating OpenCV/VLM frame observations with GPS/altitude/zone telemetry in thread-safe SQLite + FTS5.
3. **Grounded investigative Q&A** via a session-isolated LangChain agent that separates confirmed continuous tracks from probable cross-frame matches and unknown information.

---

## Key Requirements

### 1. Video, Telemetry & VLM Ingestion
- Decode MP4/AVI/MOV video frame-by-frame with OpenCV (`cv2.VideoCapture`) or process simulated text-described patrol frames as an offline fallback.
- Track continuous polygon membership via `SpatialMonitor.active_zones()` so `frame.zone` stays accurate across entry, intermediate dwell frames, exit, and re-entry without inventing false zones.
- Associate nearest-neighbor telemetry by UTC epoch timestamp within `max_association_delta_seconds` (`5.0s`), returning `None` rather than inventing stale positions.
- Report `vlm_status` honestly (`ok`, `unavailable`, `simulated`, `error`) and never fabricate detections when a VLM API is unconfigured or fails; distinguish synthetic `ColorShapeDetector` CV detections, simulated observations, CV-only fallback descriptions, mocked provider tests, and unverified live cloud VLM outputs.

### 2. Deterministic Alerting & Entity Discipline
- Enforce deterministic rules configured in `configs/security_rules.yaml` (including `restricted_hours.timezone` local timezone support and midnight crossing).
- Deduplicate repeated alerts with `dedup_key` + `alert_cooldown_seconds` and share dwell episode tracking between `SpatialMonitor` transitions and frame-level loitering rules so one incident produces one alert while separate incidents/zones remain preserved.
- Distinguish continuous `confirmed_track` (`IoUCentroidTracker`) from cross-gap `probable_match` (`confidence <= 0.90` + evidence), and reject same-frame merging of visually similar objects.

### 3. Persistent Search, Summaries & Operator UI
- Index frames, objects, events, telemetry, and alerts in SQLite WAL + FTS5, applying session and timestamp/time-window filters in SQL before `LIMIT`/`OFFSET` across `search_frames`, `search_events`, `get_telemetry`, `get_vehicle_history`, and `get_alerts`.
- Enforce strict session pinning across all 6 LangChain tools so conflicting LLM `session_id` arguments are rejected, normalize list/string `AIMessage` blocks, compute `raw_records_count` from actual returned records, and route person/intruder/plural-vehicle/`from X to Y` queries deterministically when offline.
- Produce grounded one-sentence and one-paragraph summaries using full-session SQL `MIN`/`MAX` timestamps (never truncated at 500 frames).
- Expose a FastAPI REST service (with path-traversal confinement) and a Streamlit dashboard (with upload validation and temp-file cleanup).

---

## Assumptions & Scope
- **Clock Alignment & Property Timezone**: Frame timestamps and telemetry samples share a synchronized UTC epoch clock; UTC remains configurable as default while `restricted_hours.timezone` (e.g., `UTC`, `Asia/Kolkata`) controls local restricted-hour windows and natural-language agent time-window parsing via `ZoneInfo`.
- **Simulated vs. Real Hardware & Vision**: Offline verification covers simulated patrol scenarios (`default_simulated_scenario`), synthetic color-coded OpenCV video (`datasets/demo/patrol_demo.mp4` via `ColorShapeDetector`), and mocked `GeminiVLMClient`/`OpenAIVLMClient`/LangChain chat models. Real-world aerial object detection and live cloud VLM/LLM endpoints have **not** been validated.
