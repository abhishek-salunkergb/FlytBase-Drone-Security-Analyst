# Demo Voiceover Script & Recording Checklist

## Concise Voiceover Script (3.5 Minutes / 210 Seconds)

Matches the 13 captioned segments in `demo/FlytBase_Drone_Security_Analyst_Demo.mp4`:

1. **Introduction & Sidebar Controls (0:00–0:12)**:
   "This is the FlytBase Drone Security Analyst Agent—an independently implemented system built with OpenCV, SQLite FTS5, LangChain, FastAPI, and Streamlit."
2. **Simulated Patrol, Telemetry & Alerts (0:12–0:56)**:
   "Triggering the Simulated Patrol Scenario populates the Session Summary, deterministic Security Alerts—including restricted-hours activity, restricted-zone intrusion, loitering, and repeated blue truck observations—explicitly `SIMULATED` frame descriptions, and nearest-timestamp drone telemetry."
3. **SQLite FTS5 Search & Multi-Turn LangChain Agent (0:56–2:18)**:
   "In Indexed Search, FTS5 retrieves both blue pickup truck and blue truck sightings in milliseconds. In Agent Chat, our LangChain agent invokes SQLite-backed `@tool`s across vehicles, probable-match evidence vs. confirmed continuous track IDs, midnight–2 AM time windows, and grounded session summaries."
4. **OpenCV Demo Video & FastAPI REST Endpoints (2:18–3:08)**:
   "Running `patrol_demo.mp4` uses stationary `hover_monitoring` telemetry alongside `SpatialMonitor` polygon, line-cross, and near-miss rules, rendering annotated frame thumbnails and honest `CV-ONLY (unavailable)` labeling. FastAPI `/docs` exposes secured `/upload-video`, `/process-video`, and `/agent/ask` endpoints."
5. **Verification & Benchmarks (3:08–3:30)**:
   "All 26 automated `pytest` tests and `ruff` lint checks pass, with our 1,000-frame synthetic SQLite+FTS5 benchmark ingesting in ~1.3s (`~758 frames/s`, ~23 ms FTS5 query)."

---

## Recording Checklist

- [x] Verify `.env` is absent and `.env.example` contains no secrets.
- [x] Capture live Streamlit dashboard (`Simulated Patrol Scenario`, `Summary`, `Alerts`, `Frame Descriptions`, `Telemetry`, `Indexed Search`, `Agent Chat`).
- [x] Capture live OpenCV demo (`patrol_demo.mp4`) with `Sampled Frame Previews` thumbnails and `hover_monitoring` telemetry.
- [x] Capture FastAPI Swagger UI (`/docs`) and verification summary (`ruff`, `pytest -v` — 26 passed, `scripts/scalability_benchmark.py`).
- [ ] *(Optional manual step)* Record a spoken audio track over `demo/FlytBase_Drone_Security_Analyst_Demo.mp4` using the script above.
