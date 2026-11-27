# Testing & Verification Report

All checks below reflect actual executions on Python 3.12.10 after the final code and test edits.

## 1. Lint & Automated Test Suite

- **Ruff (`ruff check src tests scripts`)**: Exit code `0` (**All checks passed!**).
- **Pytest (`pytest -v`)**: Exit code `0` (**26 passed in 14.67s**).

| Test File | Tests | Verified Scope |
| :--- | :---: | :--- |
| `tests/test_vision_core.py` | 3 | `ColorShapeDetector` 3-class HSV detection; `IoUCentroidTracker` IoU+distance continuity & expiry; `SpatialMonitor` zone enter, line cross, video-time dwell, and near-miss |
| `tests/test_video_and_telemetry.py` | 9 | OpenCV `patrol_demo.mp4` decoding, stationary `hover_monitoring` telemetry, annotated JPEG `thumbnail_b64` storage, and `object_observed` preservation; mocked VLM `ok` object merging vs `unavailable` fallback; **mocked `OpenAIVLMClient` response & rate-limit failure**; **fenced & malformed `_parse_vlm_json` parsing**; dynamic dashboard `_resolve_dashboard_vlm`; out-of-order & stale telemetry; upload validation, corrupt/missing video errors, offline VLM; simulated patrol |
| `tests/test_indexing_and_alerts.py` | 9 | SQLite + FTS5 disk persistence across reopen; `>500`-frame summary timestamp range (`550` frames); `confirmed_track` vs `probable_match` & same-frame rejection; **`_EntityMemory.observations` increment across explicit `track_id`s**; `Asia/Kolkata` local timezone midnight crossing; tracker-flicker `repeated_vehicle_entry` suppression; non-suppression of genuine repeated entries by distinct vehicles; loitering/restricted-zone/restricted-hours rules; cooldown deduplication |
| `tests/test_agent_and_api.py` | 5 | Mocked LangChain `create_agent` tool invocation + `_TimeoutChatModel` `llm_error_fallback`; all 5 assignment questions + cross-session isolation; multi-day `Asia/Kolkata` time-window parsing & follow-up preservation; 12 concurrent FastAPI `/simulate` requests across 6 threads + `/api/v1/process-video` `403` path-traversal rejection + `/api/v1/upload-video` multipart upload (`200`/`400`) + **`413` oversized upload rejection** + `404` session validation |

---

## 2. CLI & Streamlit Verification

- **Simulated Patrol (`drone-analyst simulate --session-id fix-sim`)**: Exit `0` — `6` frames, `5` events, `6` alerts.
- **OpenCV Video (`drone-analyst process-video --source datasets/demo/patrol_demo.mp4 --session-id fix-vid --sample-every 10 --max-frames 18`)**: Exit `0` — `18` frames across `hover_monitoring` and `restricted_zone`, `62` events, `8` alerts (`perimeter_line_cross`, `person_loitering`, `restricted_zone_person`, `safety_near_miss`).
- **Streamlit `AppTest`**: Exit `0`, 0 exceptions, 0 deprecation warnings (`Indexed Frames=18`, `Logged Events=62`, `Security Alerts=8`, `Zones Covered=2`).

---

## 3. Separated Performance Measurements

### A. Synthetic Database-Ingestion & Query Benchmark (`scripts/scalability_benchmark.py`, 1,000 simulated frames)
*(Measures SQLite WAL + FTS5 ingestion, entity linking, and rule evaluation without OpenCV video decoding, thumbnail encoding, or network VLM latency.)*

| Metric | Observed Measurement |
| :--- | :--- |
| Frames indexed | `1000` |
| Events indexed | `314` |
| Alerts triggered | `371` |
| Ingest + indexing time | `1.3191 s` (`758.12 frames/s`) |
| FTS5 query (`"blue truck"`, 200 hits) | `23.055 ms` |
| Time-range + zone query (75 hits) | `7.86 ms` |
| Vehicle history query (`"truck"`, 200 hits) | `4.476 ms` |
| Checkpointed SQLite DB size | `1296.0 KB` |

### B. Untested Live External Integrations
- Live cloud VLM (`GeminiVLMClient`, `OpenAIVLMClient`) and live LangChain LLM calls (`ChatGoogleGenerativeAI`, `ChatOpenAI`) were **not** executed against valid cloud API keys because `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `OPENAI_API_KEY` remain unset in this environment. Only offline failure handling, invalid-key rejection, and mocked client/model tests ran.
