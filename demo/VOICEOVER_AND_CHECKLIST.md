# Demo Voiceover Script & Recording Checklist

## Concise Voiceover Script (~2.5 Minutes)

1. **Introduction (0:00–0:20)**:
   "This is the FlytBase Drone Security Analyst Agent—an independently implemented system using OpenCV, SQLite FTS5, LangChain, FastAPI, and Streamlit."
2. **Video & Simulated Ingestion (0:20–0:55)**:
   "In the Streamlit sidebar, we can upload a validated video, run our synthetic OpenCV demo (`patrol_demo.mp4`), or trigger a simulated patrol scenario. Every sampled frame is paired with nearest-timestamp drone telemetry and an explicit `vlm_status`, never fabricating AI detections when offline."
3. **Tracking, Spatial Rules & Identity Discipline (0:55–1:30)**:
   "Our custom `IoUCentroidTracker` and `SpatialMonitor` detect perimeter line crossings, restricted-zone loitering, and forklift-person near-misses using video timestamps. Continuous tracks are marked `confirmed_track`, while cross-gap vehicle re-entries are reported as `probable_match` with evidence—and simultaneous vehicles in the same frame are never merged."
4. **FTS5 Search & Isolated Multi-Turn LangChain Agent (1:30–2:10)**:
   "SQLite WAL + FTS5 indexes frames and events safely under concurrent requests. In Agent Chat, our LangChain agent invokes SQLite-backed `@tool`s with strict per-session context isolation."
5. **Verification & Benchmarks (2:10–2:30)**:
   "All 17 automated pytest tests and ruff lint checks pass, achieving ~221 fps on offline OpenCV video processing (`patrol_demo.mp4`) and ~614 fps on synthetic 1,000-frame SQLite ingestion."

---

## Recording Checklist

- [ ] Show `.env.example` and verify no `.env` or secrets are present.
- [ ] Launch Streamlit (`.\.venv\Scripts\drone-analyst.exe dashboard`).
- [ ] Run **Simulated Patrol Scenario** and inspect `Session Summary` + `Security Alerts`.
- [ ] Run **Bundled Demo Video (`patrol_demo.mp4`)** and inspect `Frame Descriptions` + `Telemetry`.
- [ ] Demonstrate **Indexed Search** (`blue truck`, `main_gate`, `restricted_zone`).
- [ ] Ask the 5 test questions + a follow-up in **Agent Chat**.
- [ ] Terminal shot: `ruff check src tests scripts`, `pytest -v` (17 passed), and `scripts/scalability_benchmark.py`.
