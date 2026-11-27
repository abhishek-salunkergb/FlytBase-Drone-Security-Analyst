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
- Associate nearest-neighbor telemetry by UTC epoch timestamp within `max_association_delta_seconds` (`5.0s`), returning `None` rather than inventing stale positions.
- Report `vlm_status` honestly (`ok`, `unavailable`, `simulated`, `error`) and never fabricate detections when a VLM API is unconfigured or fails.

### 2. Deterministic Alerting & Entity Discipline
- Enforce deterministic rules configured in `configs/security_rules.yaml` (including `restricted_hours.timezone` local timezone support and midnight crossing).
- Deduplicate repeated alerts with `dedup_key` + `alert_cooldown_seconds`.
- Distinguish continuous `confirmed_track` (`IoUCentroidTracker`) from cross-gap `probable_match` (`confidence <= 0.90` + evidence), and reject same-frame merging of visually similar objects.

### 3. Persistent Search, Summaries & Operator UI
- Index frames, objects, events, telemetry, and alerts in SQLite WAL + FTS5.
- Produce grounded one-sentence and one-paragraph summaries using full-session SQL `MIN`/`MAX` timestamps (never truncated at 500 frames).
- Expose a FastAPI REST service (with path-traversal confinement) and a Streamlit dashboard (with upload validation and temp-file cleanup).

---

## Assumptions & Scope
- **Clock Alignment**: Frame timestamps and telemetry samples share a synchronized UTC epoch clock; restricted-hours windows convert UTC timestamps into the configured `ZoneInfo` timezone.
- **Simulated vs. Real Hardware**: Demonstrated and verified on simulated patrol scenarios (`default_simulated_scenario`) and synthetic OpenCV video (`datasets/demo/patrol_demo.mp4`), not live drone hardware or live cloud VLM/LLM endpoints.
