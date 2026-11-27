"""Grounded session summarization from full SQLite aggregate stats and alerts."""

from __future__ import annotations

from drone_analyst.indexer import FrameIndexer
from drone_analyst.models import SessionSummary


def build_session_summary(indexer: FrameIndexer, session_id: str) -> SessionSummary:
    """Build a strictly grounded one-sentence and one-paragraph summary for a session."""
    stats = indexer.get_session_stats(session_id)
    if stats["frames"] == 0:
        msg = f"No indexed frames were found for session '{session_id}'."
        return SessionSummary(session_id=session_id, one_sentence=msg, one_paragraph=msg, stats=stats)

    alerts = indexer.get_alerts(session_id=session_id, limit=100)
    start_iso = stats["min_timestamp_iso"]
    end_iso = stats["max_timestamp_iso"]
    zones = ", ".join(stats["zones"]) if stats["zones"] else "unknown zones"
    obj_counts = stats["object_observations"]
    obj_str = (
        ", ".join(f"{count} {cls}" for cls, count in sorted(obj_counts.items()))
        if obj_counts
        else "no detected objects"
    )

    one_sentence = (
        f"Session {session_id} analyzed {stats['frames']} frames across {zones} "
        f"({start_iso} to {end_iso}), recording {stats['events']} events and "
        f"{stats['alerts']} security alerts ({obj_str})."
    )

    alert_clause = (
        "No security alerts were triggered."
        if not alerts
        else "Triggered alerts: " + "; ".join(f"[{a.severity.upper()}] {a.title}" for a in alerts[:5]) + "."
    )

    probable_count = int(stats.get("probable_matches", 0))
    match_clause = (
        f" Cross-frame linking identified {probable_count} probable re-observation match(es) "
        f"supported by descriptor/zone evidence rather than continuous visual track IDs."
        if probable_count > 0
        else ""
    )

    one_paragraph = (
        f"Between {start_iso} and {end_iso}, drone patrol session '{session_id}' processed "
        f"{stats['frames']} indexed frames covering {zones}. "
        f"Observed object detections totaled {obj_str} across {stats['events']} logged events. "
        f"{alert_clause}{match_clause}"
    )

    return SessionSummary(
        session_id=session_id,
        one_sentence=one_sentence,
        one_paragraph=one_paragraph,
        stats=stats,
    )
