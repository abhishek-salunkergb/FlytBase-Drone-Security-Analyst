# AI-Assisted Development Disclosure

## Tools Used
- **Antigravity AI Coding Assistant (Gemini 4 Hydrogen)** assisted in auditing the earlier prototype, designing the independent `src/drone_analyst/` architecture, writing modules and regression tests, running verification suites, and drafting documentation.

## Audit, Reimplementation & Verification Trail
1. **Removal of Prototype Code**: Every file, test, asset, and licence file originating from the earlier `VisionGuard` prototype (`src/visionguard/`, `web/`, `configs/analytics.yaml`, `configs/cameras.yaml`, `datasets/demo/demo_scene.mp4`, and VisionGuard tests) was audited and replaced with independent implementations (`src/drone_analyst/vision/`, `scripts/generate_demo_video.py`, `tests/test_vision_core.py`).
2. **Defects Found & Independently Fixed**:
   - Added `threading.RLock()` + `persist_session_batch()` in `indexer.py` after adversarial concurrency testing failed with `sqlite3.OperationalError`.
   - Scoped `ConversationContext` by `(conversation_id, session_id)` in `agent.py` to eliminate cross-session leakage, and added `llm_error_fallback` on provider timeouts.
   - Blocked same-frame `probable_match` merging in `tracking_service.py`.
   - Added `ZoneInfo` local-timezone restricted hours (`config.py`, `alert_engine.py`), full-range `MIN`/`MAX` summary timestamps (`indexer.py`, `summarizer.py`), `ROOT` path confinement (`api.py`), and upload validation + temp cleanup (`video_processor.py`, `dashboard/app.py`).
   - Remediated tracker-flicker false alerts (`alert_engine.py`), dynamic dashboard VLM provider selection + frame thumbnails (`vlm.py`, `video_processor.py`, `dashboard/app.py`), multi-day local-timezone follow-up windows (`agent.py`), multipart upload + 404 session validation (`api.py`), and stationary hover telemetry for demo footage (`video_processor.py`).
   - Moved `save_uploaded_video_safely` out of Streamlit UI script execution after `pytest` collection exposed a bare-mode import error.
   - Fixed `_EntityMemory.observations` counter overwrite for repeated explicit `track_id`s in `tracking_service.py`, synced `demo/VOICEOVER_AND_CHECKLIST.md`, and added regression tests for HTTP `413` oversized uploads, mocked `OpenAIVLMClient`, and fenced JSON parsing.
3. **Verification**: `ruff`, `26/26` `pytest` tests, CLI `simulate` & `process-video`, Streamlit `AppTest`, and the synthetic scalability benchmark were executed directly after code edits. Live cloud VLM/LLM endpoints were not executed due to absent API keys.
