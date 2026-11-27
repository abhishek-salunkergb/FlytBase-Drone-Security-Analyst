# FlytBase Drone Security Analyst Agent

An independently implemented Drone Security Analyst Agent built with Python 3.12, OpenCV, SQLite FTS5, LangChain, FastAPI, and Streamlit.

> **Code Provenance:** All application source code in `src/drone_analyst/`, configuration in `configs/security_rules.yaml`, synthetic video generation in `scripts/generate_demo_video.py`, and tests in `tests/` are original implementations for this assignment. No third-party application codebase remains. External libraries installed via PyPI (OpenCV, FastAPI, LangChain, Streamlit, Pydantic, etc.) are listed with their licences in [NOTICE.md](NOTICE.md).

---

## Architecture Overview

1. **Computer Vision & Spatial Core (`src/drone_analyst/vision/`)**:
   - `detector.py`: `ObjectDetector` ABC, deterministic `ColorShapeDetector` (OpenCV HSV-band + contour detector for offline synthetic patrol video), and optional lazy-loaded `UltralyticsDetector`.
   - `tracker.py`: `MultiObjectTracker` ABC and `IoUCentroidTracker` combining bounding-box IoU overlap and normalized centroid distance with trajectory trails and missed-frame expiry.
   - `spatial.py`: Ray-casting `point_in_polygon`, `signed_line_side`, and timestamp-driven `SpatialMonitor` (zone enter/exit/dwell, perimeter line crossings, and vehicle-person proximity near-misses).
2. **Video, Telemetry & VLM Ingestion (`video_processor.py`, `telemetry.py`, `vlm.py`)**:
   - Decodes video frame-by-frame with OpenCV (`cv2.VideoCapture`) or ingests simulated text-described patrol frames (`SimulatedFrameInput`).
   - Associates closest drone telemetry (`lat`, `lon`, `zone`, `altitude_m`, `flight_status`) via binary search (`bisect_left`) within `max_association_delta_seconds`.
   - Calls `GeminiVLMClient` or `OpenAIVLMClient` with 20s timeouts when configured, or logs `vlm_status="unavailable"` cleanly without ever fabricating detections.
3. **Entity Linking & Thread-Safe SQLite FTS5 Index (`tracking_service.py`, `indexer.py`)**:
   - `CrossFrameEntityLinker` separates `confirmed_track` (`confidence=1.0`) from cross-gap `probable_match` (`confidence <= 0.90` + evidence), explicitly rejecting same-frame merging of visually similar objects.
   - `FrameIndexer` uses `threading.RLock()` + SQLite WAL + `FTS5` across `sessions`, `frames`, `frame_objects`, `events`, `alerts`, and `frames_fts`.
4. **Deterministic Security Alert Engine (`alert_engine.py`)**:
   - Evaluates restricted-zone person presence, loitering duration, configurable-timezone restricted hours (supporting midnight wrap-around), repeated vehicle entries, line-crossing, and near-misses with cooldown deduplication.
5. **LangChain Agent & Summarizer (`agent.py`, `summarizer.py`)**:
   - `DroneSecurityAgent` binds 6 SQLite-backed `@tool`s (`search_frames`, `search_events`, `get_telemetry`, `get_vehicle_history`, `get_alerts`, `summarize_session`) using `langchain.agents.create_agent`, isolates `ConversationContext` per `(conversation_id, session_id)`, and degrades cleanly to deterministic tool routing if offline or on provider timeouts.
6. **Interfaces (`api.py`, `cli.py`, `dashboard/app.py`)**:
   - FastAPI REST API (with workspace path confinement on `/api/v1/process-video`), CLI (`drone-analyst`), and Streamlit dashboard (with upload size/extension validation and temp-file cleanup).

---

## Installation & Setup

```powershell
cd FlytBase_Drone_Security_Analyst
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

*(Optional YOLO support)*: `uv pip install -e ".[cv]"` adds `ultralytics` (`AGPL-3.0`), which is **not** installed or required by default.

---

## Environment Configuration

Copy `.env.example` to `.env` (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

- `VLM_PROVIDER`: `none` (default offline/CV-only), `gemini`, or `openai`
- `VLM_MODEL`: e.g. `gemini-2.5-flash` or `gpt-4o-mini`
- `LLM_PROVIDER`: `none` (default deterministic LangChain-tool fallback), `gemini`, or `openai`
- `LLM_MODEL`: e.g. `gemini-2.5-flash` or `gpt-4o-mini`
- `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `OPENAI_BASE_URL`
- `DRONE_ANALYST_DB_PATH`: SQLite DB path (default `data/drone_security.db`)
- `SECURITY_RULES_CONFIG`: Rules & spatial zones YAML (default `configs/security_rules.yaml`)

---

## Execution Instructions

```powershell
# Lint & automated test suite
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m pytest -v

# Regenerate synthetic demo video (already committed under datasets/demo/patrol_demo.mp4)
.\.venv\Scripts\python.exe scripts/generate_demo_video.py

# Run simulated patrol scenario
.\.venv\Scripts\drone-analyst.exe simulate --session-id sim-demo

# Process synthetic OpenCV patrol video
.\.venv\Scripts\drone-analyst.exe process-video --source datasets/demo/patrol_demo.mp4 --sample-every 10 --max-frames 18

# Start FastAPI server (http://127.0.0.1:8000/docs)
.\.venv\Scripts\drone-analyst.exe serve

# Launch Streamlit dashboard
.\.venv\Scripts\drone-analyst.exe dashboard
```

---

## API Endpoints (`drone_analyst.api`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health and DB path |
| `GET` | `/api/v1/sessions` | List indexed patrol sessions |
| `POST` | `/api/v1/process-video` | Decode & index workspace-confined video file |
| `POST` | `/api/v1/upload-video` | Multipart video upload (`<=100 MB`) with temp cleanup |
| `POST` | `/api/v1/simulate` | Ingest simulated text-described patrol frames |
| `GET` | `/api/v1/frames` | FTS5 + object/zone/event/time-range frame search |
| `GET` | `/api/v1/events` | Filter indexed events |
| `GET` | `/api/v1/telemetry` | Retrieve frame-associated telemetry |
| `GET` | `/api/v1/alerts` | Retrieve deterministic security alerts |
| `GET` | `/api/v1/sessions/{session_id}/summary` | Grounded one-sentence and one-paragraph summary |
| `POST` | `/api/v1/agent/ask` | Session-isolated multi-turn LangChain analyst Q&A |

---

## Database Structure (`SQLite WAL + FTS5`)

- `sessions`: Patrol metadata (`session_id`, `source_type`, `source_name`, `created_at`, `base_timestamp`, `total_frames`, `status`, `summary_text`).
- `frames`: Sampled frame records (`frame_id`, `session_id`, `frame_number`, `timestamp`, `timestamp_iso`, `description`, `detected_objects_json`, `zone`, `telemetry_json`, `telemetry_delta_sec`, `event_refs_json`, `vlm_status`, `vlm_error`, `thumbnail_b64`).
- `frame_objects`: Normalized detections (`track_id`, `probable_match_id`, `match_type`, `match_confidence`, `match_evidence`, `class_name`, `descriptor`, `confidence`, `zone`).
- `events`: `object_observed` + spatial transitions (`zone_enter`, `zone_exit`, `dwell`, `line_cross`, `near_miss`).
- `alerts`: Deduplicated rule alerts with `evidence_json`, `dedup_key`, and `frame_ids_json`.
- `frames_fts`: SQLite `FTS5` virtual table over `description`, `objects_text`, and `zone`.

---

## Model Choices & Known Limitations

- **Offline CV Baseline**: `ColorShapeDetector` + `IoUCentroidTracker` executes deterministically on CPU for synthetic patrol video (`patrol_demo.mp4`), not real-world natural aerial imagery.
- **Live Cloud VLM / LLM**: `GeminiVLMClient` (`gemini-2.5-flash`) / `OpenAIVLMClient` (`gpt-4o-mini`) and `create_agent` are implemented and verified with mocks and invalid-key error probes, **not** tested against live valid cloud API keys or real drone hardware in this offline environment.
- **Simulated Telemetry**: Patrol GPS, altitude, and flight status are simulated from configured waypoints unless external `TelemetryRecord` data is supplied.
- **Probable Matching**: Cross-gap semantic re-identification caps `match_confidence <= 0.90` and never merges simultaneous same-frame detections.

---

## Submission Deliverables

- **Technical Report (PDF)**: [docs/FlytBase_Drone_Security_Analyst_Report.pdf](docs/FlytBase_Drone_Security_Analyst_Report.pdf) (generated from [docs/REPORT.md](docs/REPORT.md))
- **Architecture & Alert Diagrams**: [diagrams/architecture.svg](diagrams/architecture.svg), [diagrams/architecture.png](diagrams/architecture.png), [diagrams/alert_flow.svg](diagrams/alert_flow.svg), [diagrams/alert_flow.png](diagrams/alert_flow.png)
- **Feature Spec, Testing & AI Usage**: [docs/FEATURE_SPEC.md](docs/FEATURE_SPEC.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TESTING.md](docs/TESTING.md), [docs/AI_USAGE.md](docs/AI_USAGE.md)
- **Demo Walkthrough Video & Script**: [demo/FlytBase_Drone_Security_Analyst_Demo.mp4](demo/FlytBase_Drone_Security_Analyst_Demo.mp4) (captioned silent 3m30s recording of the live Streamlit + FastAPI workflow) and [demo/VOICEOVER_AND_CHECKLIST.md](demo/VOICEOVER_AND_CHECKLIST.md)

---

## GitHub Submission Instructions (Private Repository)

1. Create a private GitHub repository (do not publish `.env`, `.venv/`, `data/`, or any personalized assignment URL).
2. Push this directory (`FlytBase_Drone_Security_Analyst/`) to the private repository and invite `assignments@flytbase.com` as a collaborator.
