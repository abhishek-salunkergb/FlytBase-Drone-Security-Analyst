"""CLI entry point for the FlytBase Drone Security Analyst."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import uvicorn

from drone_analyst.config import get_db_path, resolve_project_path
from drone_analyst.indexer import FrameIndexer
from drone_analyst.video_processor import DroneVideoProcessor, default_simulated_scenario


def main() -> None:
    parser = argparse.ArgumentParser(prog="drone-analyst")
    sub = parser.add_subparsers(dest="command", required=True)

    vid = sub.add_parser("process-video", help="Process a video file into SQLite")
    vid.add_argument("--source", default="datasets/demo/patrol_demo.mp4")
    vid.add_argument("--session-id", default=None)
    vid.add_argument("--sample-every", type=int, default=10)
    vid.add_argument("--max-frames", type=int, default=None)
    vid.add_argument("--enable-vlm", action="store_true")

    sim = sub.add_parser("simulate", help="Run the default simulated patrol scenario")
    sim.add_argument("--session-id", default=None)

    srv = sub.add_parser("serve", help="Run the FastAPI server")
    srv.add_argument("--host", default=os.getenv("API_HOST", "127.0.0.1"))
    srv.add_argument("--port", type=int, default=int(os.getenv("API_PORT", "8000")))

    sub.add_parser("dashboard", help="Launch the Streamlit dashboard")

    args = parser.parse_args()
    if args.command == "serve":
        uvicorn.run("drone_analyst.api:app", host=args.host, port=args.port, reload=False)
        return
    if args.command == "dashboard":
        app_path = resolve_project_path("src/drone_analyst/dashboard/app.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)
        return

    indexer = FrameIndexer(get_db_path())
    try:
        proc = DroneVideoProcessor(indexer=indexer)
        if args.command == "process-video":
            report = proc.process_video(
                resolve_project_path(args.source),
                session_id=args.session_id,
                sample_every_n_frames=args.sample_every,
                max_frames=args.max_frames,
                enable_vlm=args.enable_vlm,
            )
        else:
            report = proc.process_simulated_frames(
                default_simulated_scenario(),
                session_id=args.session_id,
            )
        print(
            json.dumps(
                {
                    "session_id": report.session_id,
                    "frames_processed": report.frames_processed,
                    "events_count": report.events_count,
                    "alerts_count": report.alerts_count,
                    "summary_one_sentence": report.summary_one_sentence,
                    "summary_one_paragraph": report.summary_one_paragraph,
                },
                indent=2,
            )
        )
    finally:
        indexer.close()


if __name__ == "__main__":
    main()
