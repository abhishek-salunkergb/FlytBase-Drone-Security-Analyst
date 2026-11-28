"""Thread-safe SQLite + FTS5 indexer for frames, objects, events, telemetry, and alerts."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from drone_analyst.models import (
    DetectedObject,
    FrameRecord,
    SecurityAlert,
    SecurityEvent,
    TelemetryRecord,
    utc_iso,
)


def _sanitize_fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw.strip())
    if not tokens:
        return ""
    return " AND ".join(f'"{tok}"*' for tok in tokens)


def _append_time_filters(
    clauses: list[str],
    params: list[Any],
    ts_col: str,
    start_ts: float | None = None,
    end_ts: float | None = None,
    time_windows: list[tuple[float, float]] | None = None,
) -> None:
    """Append parameterized SQL timestamp and multi-window predicates before LIMIT."""
    if start_ts is not None:
        clauses.append(f"{ts_col} >= ?")
        params.append(start_ts)
    if end_ts is not None:
        clauses.append(f"{ts_col} <= ?")
        params.append(end_ts)
    if time_windows:
        win_clauses = [f"({ts_col} >= ? AND {ts_col} <= ?)" for _ in time_windows]
        clauses.append("(" + " OR ".join(win_clauses) + ")")
        for w_start, w_end in time_windows:
            params.extend([w_start, w_end])


class FrameIndexer:
    """Thread-safe SQLite + FTS5 persistence and query engine."""

    def __init__(self, db_path: str | Path = "data/drone_security.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA busy_timeout=5000;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    base_timestamp REAL NOT NULL,
                    total_frames INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'running',
                    summary_text TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    frame_number INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    description TEXT NOT NULL,
                    detected_objects_json TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    telemetry_json TEXT,
                    telemetry_delta_sec REAL,
                    event_refs_json TEXT NOT NULL,
                    vlm_status TEXT NOT NULL,
                    vlm_error TEXT,
                    thumbnail_b64 TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS frame_objects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    track_id INTEGER,
                    probable_match_id TEXT,
                    match_type TEXT NOT NULL,
                    match_confidence REAL,
                    match_evidence TEXT,
                    class_name TEXT NOT NULL,
                    descriptor TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    zone TEXT NOT NULL,
                    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    track_id INTEGER,
                    probable_match_id TEXT,
                    class_name TEXT,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    rule_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    dedup_key TEXT NOT NULL,
                    frame_ids_json TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    session_id UNINDEXED,
                    description,
                    objects_text,
                    zone
                );

                CREATE INDEX IF NOT EXISTS idx_frames_session_ts ON frames(session_id, timestamp);
                CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
                CREATE INDEX IF NOT EXISTS idx_objects_session_class ON frame_objects(session_id, class_name);
                CREATE INDEX IF NOT EXISTS idx_objects_descriptor ON frame_objects(descriptor);
                CREATE INDEX IF NOT EXISTS idx_events_session_type_ts ON events(session_id, event_type, timestamp);
                CREATE INDEX IF NOT EXISTS idx_alerts_session_ts ON alerts(session_id, timestamp);
                """
            )
            cols = {
                r[1] for r in self._conn.execute("PRAGMA table_info(frames)").fetchall()
            }
            if "thumbnail_b64" not in cols:
                self._conn.execute("ALTER TABLE frames ADD COLUMN thumbnail_b64 TEXT")
            self._conn.commit()

    def create_session(
        self,
        session_id: str,
        source_type: str,
        source_name: str,
        created_at: float,
        base_timestamp: float,
    ) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM frames_fts WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.execute(
                """
                INSERT INTO sessions(session_id, source_type, source_name, created_at, base_timestamp, status)
                VALUES (?, ?, ?, ?, ?, 'running')
                """,
                (session_id, source_type, source_name, created_at, base_timestamp),
            )
            self._conn.commit()

    def finalize_session(
        self,
        session_id: str,
        total_frames: int,
        status: str = "completed",
        summary_text: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sessions SET total_frames = ?, status = ?, summary_text = ?
                WHERE session_id = ?
                """,
                (total_frames, status, summary_text, session_id),
            )
            self._conn.commit()

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def persist_session_batch(
        self,
        frames: list[FrameRecord],
        events: list[SecurityEvent],
        alerts: list[SecurityAlert],
    ) -> None:
        """Atomically persist all frames, events, and alerts for a batch under a single lock."""
        with self._lock:
            for frame in frames:
                self._insert_frame_unlocked(frame)
            for ev in events:
                self._insert_event_unlocked(ev)
            for alt in alerts:
                self._insert_alert_unlocked(alt)
            self._conn.commit()

    def _insert_frame_unlocked(self, frame: FrameRecord) -> None:
        objects_json = json.dumps([o.model_dump() for o in frame.detected_objects])
        telemetry_json = frame.telemetry.model_dump_json() if frame.telemetry else None
        event_refs_json = json.dumps(frame.event_refs)

        self._conn.execute(
            """
            INSERT OR REPLACE INTO frames(
                frame_id, session_id, frame_number, timestamp, timestamp_iso,
                description, detected_objects_json, zone, telemetry_json,
                telemetry_delta_sec, event_refs_json, vlm_status, vlm_error, thumbnail_b64
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                frame.frame_id,
                frame.session_id,
                frame.frame_number,
                frame.timestamp,
                frame.timestamp_iso,
                frame.description,
                objects_json,
                frame.zone,
                telemetry_json,
                frame.telemetry_delta_sec,
                event_refs_json,
                frame.vlm_status,
                frame.vlm_error,
                frame.thumbnail_b64,
            ),
        )

        self._conn.execute("DELETE FROM frame_objects WHERE frame_id = ?", (frame.frame_id,))
        for obj in frame.detected_objects:
            self._conn.execute(
                """
                INSERT INTO frame_objects(
                    frame_id, session_id, timestamp, track_id, probable_match_id,
                    match_type, match_confidence, match_evidence, class_name,
                    descriptor, confidence, zone
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    frame.session_id,
                    frame.timestamp,
                    obj.track_id,
                    obj.probable_match_id,
                    obj.match_type,
                    obj.match_confidence,
                    obj.match_evidence,
                    obj.class_name,
                    obj.descriptor,
                    obj.confidence,
                    frame.zone,
                ),
            )

        objects_text = " ".join(
            f"{o.class_name} {o.descriptor}".strip() for o in frame.detected_objects
        )
        self._conn.execute("DELETE FROM frames_fts WHERE frame_id = ?", (frame.frame_id,))
        self._conn.execute(
            """
            INSERT INTO frames_fts(frame_id, session_id, description, objects_text, zone)
            VALUES (?, ?, ?, ?, ?)
            """,
            (frame.frame_id, frame.session_id, frame.description, objects_text, frame.zone),
        )

    def _insert_event_unlocked(self, event: SecurityEvent) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO events(
                event_id, session_id, frame_id, timestamp, timestamp_iso,
                event_type, zone, track_id, probable_match_id, class_name,
                severity, message, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.session_id,
                event.frame_id,
                event.timestamp,
                event.timestamp_iso,
                event.event_type,
                event.zone,
                event.track_id,
                event.probable_match_id,
                event.class_name,
                event.severity,
                event.message,
                json.dumps(event.metadata),
            ),
        )

    def _insert_alert_unlocked(self, alert: SecurityAlert) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO alerts(
                alert_id, session_id, rule_name, severity, zone, timestamp,
                timestamp_iso, title, description, evidence_json, dedup_key, frame_ids_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.alert_id,
                alert.session_id,
                alert.rule_name,
                alert.severity,
                alert.zone,
                alert.timestamp,
                alert.timestamp_iso,
                alert.title,
                alert.description,
                json.dumps(alert.evidence),
                alert.dedup_key,
                json.dumps(alert.frame_ids),
            ),
        )

    def index_frame(self, frame: FrameRecord, commit: bool = True) -> None:
        with self._lock:
            self._insert_frame_unlocked(frame)
            if commit:
                self._conn.commit()

    def index_event(self, event: SecurityEvent, commit: bool = True) -> None:
        with self._lock:
            self._insert_event_unlocked(event)
            if commit:
                self._conn.commit()

    def index_alert(self, alert: SecurityAlert, commit: bool = True) -> None:
        with self._lock:
            self._insert_alert_unlocked(alert)
            if commit:
                self._conn.commit()

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def _row_to_frame(self, row: sqlite3.Row) -> FrameRecord:
        objs = [DetectedObject(**item) for item in json.loads(row["detected_objects_json"])]
        tel = TelemetryRecord(**json.loads(row["telemetry_json"])) if row["telemetry_json"] else None
        refs = json.loads(row["event_refs_json"])
        return FrameRecord(
            frame_id=row["frame_id"],
            session_id=row["session_id"],
            frame_number=row["frame_number"],
            timestamp=row["timestamp"],
            timestamp_iso=row["timestamp_iso"],
            description=row["description"],
            vlm_status=row["vlm_status"],
            vlm_error=row["vlm_error"],
            detected_objects=objs,
            zone=row["zone"],
            telemetry=tel,
            telemetry_delta_sec=row["telemetry_delta_sec"],
            event_refs=refs,
            thumbnail_b64=row["thumbnail_b64"],
        )

    def search_frames(
        self,
        query: str | None = None,
        obj: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        zone: str | None = None,
        event_type: str | None = None,
        session_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        time_windows: list[tuple[float, float]] | None = None,
    ) -> list[FrameRecord]:
        """Search indexed frames using FTS5 text matching plus relational filters."""
        clauses: list[str] = []
        params: list[Any] = []
        joins: list[str] = []

        fts_expr = _sanitize_fts_query(query or "")
        if fts_expr:
            joins.append("JOIN frames_fts ON frames.frame_id = frames_fts.frame_id")
            clauses.append("frames_fts MATCH ?")
            params.append(fts_expr)

        if session_id:
            clauses.append("frames.session_id = ?")
            params.append(session_id)
        if zone:
            clauses.append("LOWER(frames.zone) LIKE ?")
            params.append(f"%{zone.lower()}%")
        _append_time_filters(
            clauses,
            params,
            "frames.timestamp",
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=time_windows,
        )
        if obj:
            clauses.append(
                """EXISTS (
                    SELECT 1 FROM frame_objects fo
                    WHERE fo.frame_id = frames.frame_id
                      AND (LOWER(fo.class_name) LIKE ? OR LOWER(fo.descriptor) LIKE ?)
                )"""
            )
            like_obj = f"%{obj.lower()}%"
            params.extend([like_obj, like_obj])
        if event_type:
            clauses.append(
                """EXISTS (
                    SELECT 1 FROM events ev
                    WHERE ev.frame_id = frames.frame_id
                      AND LOWER(ev.event_type) = ?
                )"""
            )
            params.append(event_type.lower())

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        join_sql = " ".join(joins)
        sql = f"""
            SELECT frames.* FROM frames
            {join_sql}
            {where_sql}
            ORDER BY frames.timestamp ASC
            LIMIT ? OFFSET ?
        """
        params.extend([max(1, min(limit, 5000)), max(0, offset)])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_frame(r) for r in rows]

    def search_events(
        self,
        event_type: str | None = None,
        zone: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        session_id: str | None = None,
        object_query: str | None = None,
        limit: int = 100,
        offset: int = 0,
        time_windows: list[tuple[float, float]] | None = None,
    ) -> list[SecurityEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if event_type:
            clauses.append("LOWER(event_type) = ?")
            params.append(event_type.lower())
        if zone:
            clauses.append("LOWER(zone) LIKE ?")
            params.append(f"%{zone.lower()}%")
        _append_time_filters(
            clauses,
            params,
            "timestamp",
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=time_windows,
        )
        if object_query:
            clauses.append("(LOWER(COALESCE(class_name, '')) LIKE ? OR LOWER(message) LIKE ?)")
            like_q = f"%{object_query.lower()}%"
            params.extend([like_q, like_q])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM events {where_sql} ORDER BY timestamp ASC LIMIT ? OFFSET ?"
        params.extend([max(1, min(limit, 5000)), max(0, offset)])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [
                SecurityEvent(
                    event_id=r["event_id"],
                    session_id=r["session_id"],
                    frame_id=r["frame_id"],
                    timestamp=r["timestamp"],
                    timestamp_iso=r["timestamp_iso"],
                    event_type=r["event_type"],
                    zone=r["zone"],
                    track_id=r["track_id"],
                    probable_match_id=r["probable_match_id"],
                    class_name=r["class_name"],
                    severity=r["severity"],
                    message=r["message"],
                    metadata=json.loads(r["metadata_json"]),
                )
                for r in rows
            ]

    def get_telemetry(
        self,
        session_id: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        zone: str | None = None,
        limit: int = 100,
        offset: int = 0,
        time_windows: list[tuple[float, float]] | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["telemetry_json IS NOT NULL"]
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if zone:
            clauses.append("LOWER(zone) LIKE ?")
            params.append(f"%{zone.lower()}%")
        _append_time_filters(
            clauses,
            params,
            "timestamp",
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=time_windows,
        )

        sql = (
            "SELECT frame_id, session_id, frame_number, timestamp, timestamp_iso, "
            "telemetry_json, telemetry_delta_sec FROM frames WHERE "
            + " AND ".join(clauses)
            + " ORDER BY timestamp ASC LIMIT ? OFFSET ?"
        )
        params.extend([max(1, min(limit, 5000)), max(0, offset)])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            output = []
            for r in rows:
                tel = json.loads(r["telemetry_json"])
                tel["frame_id"] = r["frame_id"]
                tel["frame_number"] = r["frame_number"]
                tel["telemetry_delta_sec"] = r["telemetry_delta_sec"]
                output.append(tel)
            return output

    def get_vehicle_history(
        self,
        vehicle_query: str | None = None,
        session_id: str | None = None,
        zone: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[tuple[float, float]] | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        vehicle_classes = ("car", "truck", "van", "forklift", "vehicle")
        placeholders = ",".join("?" for _ in vehicle_classes)
        clauses = [f"LOWER(fo.class_name) IN ({placeholders})"]
        params: list[Any] = list(vehicle_classes)
        if session_id:
            clauses.append("fo.session_id = ?")
            params.append(session_id)
        if zone:
            clauses.append("LOWER(fo.zone) LIKE ?")
            params.append(f"%{zone.lower()}%")
        _append_time_filters(
            clauses,
            params,
            "fo.timestamp",
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=time_windows,
        )
        if vehicle_query:
            tokens = [t for t in re.findall(r"[a-z0-9]+", vehicle_query.lower()) if t]
            for tok in tokens:
                clauses.append(
                    "(LOWER(fo.descriptor) LIKE ? OR LOWER(fo.class_name) LIKE ? OR LOWER(f.description) LIKE ?)"
                )
                like_v = f"%{tok}%"
                params.extend([like_v, like_v, like_v])

        sql = f"""
            SELECT fo.*, f.timestamp_iso, f.description AS frame_description
            FROM frame_objects fo
            JOIN frames f ON fo.frame_id = f.frame_id
            WHERE {' AND '.join(clauses)}
            ORDER BY fo.timestamp ASC
            LIMIT ? OFFSET ?
        """
        params.extend([max(1, min(limit, 5000)), max(0, offset)])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_alerts(
        self,
        session_id: str | None = None,
        severity: str | None = None,
        rule_name: str | None = None,
        limit: int = 100,
        zone: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        time_windows: list[tuple[float, float]] | None = None,
        offset: int = 0,
    ) -> list[SecurityAlert]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if severity:
            clauses.append("LOWER(severity) = ?")
            params.append(severity.lower())
        if rule_name:
            clauses.append("LOWER(rule_name) = ?")
            params.append(rule_name.lower())
        if zone:
            clauses.append("LOWER(zone) LIKE ?")
            params.append(f"%{zone.lower()}%")
        _append_time_filters(
            clauses,
            params,
            "timestamp",
            start_ts=start_ts,
            end_ts=end_ts,
            time_windows=time_windows,
        )
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM alerts {where_sql} ORDER BY timestamp ASC LIMIT ? OFFSET ?"
        params.extend([max(1, min(limit, 5000)), max(0, offset)])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [
                SecurityAlert(
                    alert_id=r["alert_id"],
                    session_id=r["session_id"],
                    rule_name=r["rule_name"],
                    severity=r["severity"],
                    zone=r["zone"],
                    timestamp=r["timestamp"],
                    timestamp_iso=r["timestamp_iso"],
                    title=r["title"],
                    description=r["description"],
                    evidence=json.loads(r["evidence_json"]),
                    dedup_key=r["dedup_key"],
                    frame_ids=json.loads(r["frame_ids_json"]),
                )
                for r in rows
            ]

    def get_session_stats(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            agg = self._conn.execute(
                "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM frames WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            frames_count = int(agg[0] or 0)
            min_ts = float(agg[1]) if agg[1] is not None else None
            max_ts = float(agg[2]) if agg[2] is not None else None

            events_count = self._conn.execute(
                "SELECT COUNT(*) FROM events WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            alerts_count = self._conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            zones = [
                r[0]
                for r in self._conn.execute(
                    "SELECT DISTINCT zone FROM frames WHERE session_id = ? ORDER BY zone",
                    (session_id,),
                ).fetchall()
            ]
            classes = {
                r[0]: r[1]
                for r in self._conn.execute(
                    "SELECT class_name, COUNT(*) FROM frame_objects WHERE session_id = ? GROUP BY class_name",
                    (session_id,),
                ).fetchall()
            }
            probable_count = self._conn.execute(
                "SELECT COUNT(*) FROM frame_objects WHERE session_id = ? AND match_type = 'probable_match'",
                (session_id,),
            ).fetchone()[0]
            return {
                "session_id": session_id,
                "frames": frames_count,
                "events": events_count,
                "alerts": alerts_count,
                "zones": zones,
                "object_observations": classes,
                "probable_matches": probable_count,
                "min_timestamp": min_ts,
                "max_timestamp": max_ts,
                "min_timestamp_iso": utc_iso(min_ts) if min_ts is not None else None,
                "max_timestamp_iso": utc_iso(max_ts) if max_ts is not None else None,
            }
