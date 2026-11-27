"""Scalability benchmark on a synthetic dataset of configurable frame count."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from drone_analyst.indexer import FrameIndexer
from drone_analyst.video_processor import DroneVideoProcessor, SimulatedFrameInput


def run_benchmark(num_frames: int = 1000) -> dict:
    zones = ["main_gate", "perimeter_north", "restricted_zone", "loading_bay"]
    base_ts = 1_764_201_600.0
    frames: list[SimulatedFrameInput] = []
    for i in range(num_frames):
        zone = zones[i % len(zones)]
        if i % 5 == 0:
            desc = f"Blue pickup truck passing {zone} sector at step {i}."
            objs = [{"class_name": "truck", "descriptor": "blue pickup truck", "confidence": 0.9}]
        elif i % 7 == 0:
            desc = f"Person patrolling near {zone} equipment area at step {i}."
            objs = [{"class_name": "person", "descriptor": "person", "confidence": 0.88}]
        else:
            desc = f"Clear aerial scan over {zone} at step {i}."
            objs = []
        frames.append(
            SimulatedFrameInput(
                timestamp=base_ts + i * 2.0,
                zone=zone,
                description=desc,
                objects=objs,
            )
        )

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bench.db"
        indexer = FrameIndexer(db_path)
        try:
            proc = DroneVideoProcessor(indexer=indexer)
            t0 = time.perf_counter()
            report = proc.process_simulated_frames(frames, session_id="bench-1000")
            ingest_sec = time.perf_counter() - t0

            t_fts = time.perf_counter()
            fts_hits = indexer.search_frames(query="blue truck", session_id="bench-1000", limit=500)
            fts_ms = (time.perf_counter() - t_fts) * 1000.0

            t_range = time.perf_counter()
            range_hits = indexer.search_frames(
                start_ts=base_ts + 200.0,
                end_ts=base_ts + 800.0,
                zone="restricted_zone",
                session_id="bench-1000",
                limit=500,
            )
            range_ms = (time.perf_counter() - t_range) * 1000.0

            t_veh = time.perf_counter()
            veh_hits = indexer.get_vehicle_history(vehicle_query="truck", session_id="bench-1000")
            veh_ms = (time.perf_counter() - t_veh) * 1000.0

            indexer._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db_bytes = db_path.stat().st_size
            return {
                "frames_indexed": report.frames_processed,
                "events_indexed": report.events_count,
                "alerts_triggered": report.alerts_count,
                "ingest_seconds": round(ingest_sec, 4),
                "frames_per_second": round(report.frames_processed / max(ingest_sec, 1e-6), 2),
                "fts5_query_ms": round(fts_ms, 3),
                "fts5_hits": len(fts_hits),
                "time_zone_query_ms": round(range_ms, 3),
                "time_zone_hits": len(range_hits),
                "vehicle_history_query_ms": round(veh_ms, 3),
                "vehicle_history_hits": len(veh_hits),
                "sqlite_size_kb": round(db_bytes / 1024.0, 2),
            }
        finally:
            indexer.close()


if __name__ == "__main__":
    print(json.dumps(run_benchmark(1000), indent=2))
