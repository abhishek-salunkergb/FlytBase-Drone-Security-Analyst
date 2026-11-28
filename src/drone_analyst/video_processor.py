"""Frame-by-frame OpenCV video processor and simulated frame ingestion pipeline."""

from __future__ import annotations

import base64
import re
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from drone_analyst.alert_engine import SecurityAlertEngine
from drone_analyst.config import SecurityRulesConfig, load_security_config
from drone_analyst.indexer import FrameIndexer
from drone_analyst.models import (
    DetectedObject,
    FrameRecord,
    SecurityAlert,
    SecurityEvent,
    TelemetryRecord,
)
from drone_analyst.summarizer import build_session_summary
from drone_analyst.telemetry import associate_telemetry, simulate_telemetry_stream
from drone_analyst.tracking_service import CrossFrameEntityLinker
from drone_analyst.vision.detector import ColorShapeDetector, ObjectDetector, UltralyticsDetector
from drone_analyst.vision.spatial import SpatialMonitor
from drone_analyst.vision.tracker import IoUCentroidTracker
from drone_analyst.vlm import UnavailableVLMClient, VLMClient, build_vlm_client


class VideoProcessingError(ValueError):
    """Raised when a video source is missing, invalid, or unreadable."""


MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB safety bound
ALLOWED_UPLOAD_SUFFIXES = {".mp4", ".avi", ".mov"}


def save_uploaded_video_safely(
    filename: str,
    payload: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Path:
    """Validate uploaded video extension/size and write to a temporary file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise VideoProcessingError(
            f"Unsupported video extension '{suffix}'. Allowed: {sorted(ALLOWED_UPLOAD_SUFFIXES)}"
        )
    if not payload:
        raise VideoProcessingError("Uploaded video file is empty")
    if len(payload) > max_bytes:
        raise VideoProcessingError(f"Uploaded video exceeds {max_bytes // (1024 * 1024)} MB limit")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(payload)
        return Path(tmp.name)


@dataclass(slots=True)
class SimulatedFrameInput:
    """Input record for simulated text-described frames."""

    timestamp: float
    description: str
    zone: str = "main_gate"
    objects: list[dict[str, Any]] = field(default_factory=list)
    telemetry: TelemetryRecord | None = None


@dataclass(slots=True)
class ProcessingReport:
    """Summary metrics returned after processing a video or simulated session."""

    session_id: str
    frames_processed: int
    events_count: int
    alerts_count: int
    vlm_ok_frames: int
    vlm_unavailable_frames: int
    elapsed_seconds: float
    summary_one_sentence: str
    summary_one_paragraph: str


_SIMPLE_OBJECT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("truck", re.compile(r"\b(?:(red|blue|white|black|silver|gray|grey|green|yellow)\s+)?(?:pickup\s+)?truck\b", re.I)),
    ("car", re.compile(r"\b(?:(red|blue|white|black|silver|gray|grey|green|yellow)\s+)?(?:car|sedan|suv)\b", re.I)),
    ("van", re.compile(r"\b(?:(red|blue|white|black|silver|gray|grey|green|yellow)\s+)?van\b", re.I)),
    ("forklift", re.compile(r"\b(?:(red|blue|white|black|silver|gray|grey|green|yellow)\s+)?forklift\b", re.I)),
    ("person", re.compile(r"\b(person|pedestrian|individual|intruder|worker|man|woman)\b", re.I)),
]


def extract_objects_from_text(description: str) -> list[dict[str, Any]]:
    """Deterministically extract structured object cues from a simulated frame description."""
    found: list[dict[str, Any]] = []
    for cls_name, pattern in _SIMPLE_OBJECT_PATTERNS:
        for match in pattern.finditer(description):
            phrase = match.group(0).strip().lower()
            found.append({"class_name": cls_name, "descriptor": phrase, "confidence": 0.9})
    return found


def default_simulated_scenario(base_timestamp: float = 1_764_201_600.0) -> list[SimulatedFrameInput]:
    """Return a realistic overnight patrol scenario (1_764_201_600.0 == 2025-11-27T00:00:00Z)."""
    return [
        SimulatedFrameInput(
            timestamp=base_timestamp + 15.0,
            zone="main_gate",
            description="Blue pickup truck approaching and entering the main gate access lane.",
            objects=[{"class_name": "truck", "descriptor": "blue pickup truck", "confidence": 0.92}],
        ),
        SimulatedFrameInput(
            timestamp=base_timestamp + 45.0,
            zone="perimeter_north",
            description="Empty perimeter fence line along the north sector; clear visibility.",
            objects=[],
        ),
        SimulatedFrameInput(
            timestamp=base_timestamp + 75.0,
            zone="restricted_zone",
            description="Person walking near the restricted_zone storage enclosure.",
            objects=[{"class_name": "person", "descriptor": "person in dark jacket", "confidence": 0.91}],
        ),
        SimulatedFrameInput(
            timestamp=base_timestamp + 82.0,
            zone="restricted_zone",
            description="Person remains stationary inside the restricted_zone near equipment racks.",
            objects=[{"class_name": "person", "descriptor": "person in dark jacket", "confidence": 0.90}],
        ),
        SimulatedFrameInput(
            timestamp=base_timestamp + 140.0,
            zone="main_gate",
            description="Blue truck observed again exiting past the main gate checkpoint.",
            objects=[{"class_name": "truck", "descriptor": "blue truck", "confidence": 0.88}],
        ),
        SimulatedFrameInput(
            timestamp=base_timestamp + 180.0,
            zone="loading_bay",
            description="White delivery van parked at the loading bay dock.",
            objects=[{"class_name": "van", "descriptor": "white delivery van", "confidence": 0.89}],
        ),
    ]


def _encode_thumbnail_b64(frame: Any, objects: list[DetectedObject], max_width: int = 320) -> str | None:
    """Render compact annotated JPEG thumbnail as base64 for dashboard evidence."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    canvas = frame.copy()
    for obj in objects:
        if obj.bbox:
            x1, y1, x2, y2 = (int(v) for v in obj.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 230, 120), 2)
            label = f"{obj.class_name} #{obj.track_id}" if obj.track_id is not None else obj.class_name
            cv2.putText(canvas, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 230, 120), 1)
    h, w = canvas.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        canvas = cv2.resize(canvas, (max_width, max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


class DroneVideoProcessor:
    """Coordinates OpenCV/simulated frame ingestion, VLM, CV tracking, telemetry, and indexing."""

    def __init__(
        self,
        indexer: FrameIndexer,
        rules_config: SecurityRulesConfig | None = None,
        vlm_client: VLMClient | None = None,
        detector_backend: str = "color_shape",
    ) -> None:
        self.indexer = indexer
        self.rules_config = rules_config or load_security_config()
        self.vlm_client = vlm_client or build_vlm_client()
        self.detector_backend = detector_backend

    def _build_detector(self) -> ObjectDetector:
        if self.detector_backend == "ultralytics":
            return UltralyticsDetector()
        return ColorShapeDetector()

    def process_video(
        self,
        video_path: str | Path,
        session_id: str | None = None,
        base_timestamp: float | None = None,
        sample_every_n_frames: int = 10,
        max_frames: int | None = None,
        telemetry_stream: list[TelemetryRecord] | None = None,
        enable_vlm: bool = True,
        default_zone: str | None = None,
        vlm_client: VLMClient | None = None,
        simulate_patrol_telemetry: bool = False,
    ) -> ProcessingReport:
        """Process a video file frame-by-frame with OpenCV and index all findings."""
        if sample_every_n_frames < 1:
            raise VideoProcessingError("sample_every_n_frames must be >= 1")

        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise VideoProcessingError(f"Video file does not exist: {video_path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise VideoProcessingError(f"Cannot open video file with OpenCV: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 24.0
        total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            cap.release()
            raise VideoProcessingError(f"Invalid video dimensions ({width}x{height}) for: {video_path}")

        started = time.perf_counter()
        sid = session_id or f"vid-{uuid.uuid4().hex[:8]}"
        start_ts = base_timestamp if base_timestamp is not None else time.time()
        est_duration = max(10.0, (total_raw_frames / fps) if total_raw_frames > 0 else 30.0)
        if telemetry_stream is not None:
            tel_stream = telemetry_stream
        else:
            # Stationary camera/demo footage defaults to fixed hover telemetry instead of moving patrol waypoints
            tel_zone = default_zone if default_zone is not None else (None if simulate_patrol_telemetry else "hover_monitoring")
            tel_stream = simulate_telemetry_stream(
                start_timestamp=start_ts,
                duration_seconds=est_duration + 5.0,
                sample_interval_seconds=1.0,
                config=self.rules_config,
                fixed_zone=tel_zone,
            )

        self.indexer.create_session(
            session_id=sid,
            source_type="video",
            source_name=path.name,
            created_at=time.time(),
            base_timestamp=start_ts,
        )

        detector = self._build_detector()
        tracker = IoUCentroidTracker()
        spatial_monitor = SpatialMonitor(
            zones=self.rules_config.spatial_zones,
            lines=self.rules_config.perimeter_lines,
            near_miss_distance_px=self.rules_config.near_miss_distance_px,
        )
        linker = CrossFrameEntityLinker()
        alert_engine = SecurityAlertEngine(self.rules_config)

        active_vlm = vlm_client if vlm_client is not None else self.vlm_client
        vlm = active_vlm if enable_vlm else UnavailableVLMClient("VLM disabled for run")
        frames_batch: list[FrameRecord] = []
        events_batch: list[SecurityEvent] = []
        alerts_batch: list[SecurityAlert] = []
        vlm_ok = 0
        vlm_unavail = 0
        frame_idx = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % sample_every_n_frames != 0:
                    frame_idx += 1
                    continue

                frame_ts = round(start_ts + (frame_idx / fps), 3)
                frame_id = f"{sid}-f{frame_idx:05d}"

                detections = detector.detect(frame)
                tracks = tracker.update(detections)
                spatial_events = spatial_monitor.evaluate(tracks, timestamp=frame_ts)

                tel, delta_sec = associate_telemetry(
                    frame_ts,
                    tel_stream,
                    max_delta_seconds=self.rules_config.max_association_delta_seconds,
                )
                occupied_zones = spatial_monitor.active_zones(tracks)
                if default_zone:
                    zone = default_zone
                elif occupied_zones:
                    zone = occupied_zones[0]
                else:
                    zone = tel.zone if tel else "unknown"
                    for sev in spatial_events:
                        if sev.event_type in {"zone_enter", "dwell"} and sev.zone:
                            zone = sev.zone
                            break

                linked_objects = linker.link_cv_tracks(
                    tracks, timestamp=frame_ts, zone=zone, frame_id=frame_id
                )

                vlm_res = vlm.describe_frame(
                    frame,
                    context=f"zone={zone}, timestamp={frame_ts}, cv_objects={[o.class_name for o in linked_objects]}",
                )
                if vlm_res.status == "ok" and vlm_res.description:
                    vlm_status = "ok"
                    vlm_error = None
                    description = vlm_res.description
                    vlm_ok += 1
                    if vlm_res.objects:
                        existing_classes = {o.class_name for o in linked_objects}
                        extra_vlm_objs = [
                            o
                            for o in vlm_res.objects
                            if str(o.get("class_name", "")).lower().strip() not in existing_classes
                        ]
                        if extra_vlm_objs:
                            linked_objects.extend(
                                linker.link_semantic_objects(
                                    extra_vlm_objs,
                                    timestamp=frame_ts,
                                    zone=zone,
                                    frame_id=frame_id,
                                )
                            )
                else:
                    vlm_status = "unavailable" if vlm_res.status == "unavailable" else "error"
                    vlm_error = vlm_res.error
                    vlm_unavail += 1
                    tag = "VLM unavailable" if vlm_status == "unavailable" else "VLM error"
                    if linked_objects:
                        obj_summary = ", ".join(
                            f"{o.class_name} (track #{o.track_id})" for o in linked_objects
                        )
                        description = f"[CV-only | {tag}] Detected {obj_summary} in {zone}."
                    else:
                        description = f"[CV-only | {tag}] No CV objects detected in {zone}."

                sec_events, sec_alerts = alert_engine.evaluate_frame(
                    session_id=sid,
                    frame_id=frame_id,
                    timestamp=frame_ts,
                    zone=zone,
                    objects=linked_objects,
                    spatial_events=spatial_events,
                )

                record = FrameRecord(
                    frame_id=frame_id,
                    session_id=sid,
                    frame_number=frame_idx,
                    timestamp=frame_ts,
                    description=description,
                    vlm_status=vlm_status,  # type: ignore[arg-type]
                    vlm_error=vlm_error,
                    detected_objects=linked_objects,
                    zone=zone,
                    telemetry=tel,
                    telemetry_delta_sec=delta_sec,
                    event_refs=[e.event_id for e in sec_events],
                    thumbnail_b64=_encode_thumbnail_b64(frame, linked_objects),
                )
                frames_batch.append(record)
                events_batch.extend(sec_events)
                alerts_batch.extend(sec_alerts)
                frame_idx += 1

                if max_frames is not None and len(frames_batch) >= max_frames:
                    break
        finally:
            cap.release()

        if not frames_batch:
            self.indexer.finalize_session(sid, 0, status="failed", summary_text="No frames decoded.")
            raise VideoProcessingError(f"Decoded 0 frames from video: {video_path}")

        self.indexer.persist_session_batch(frames_batch, events_batch, alerts_batch)
        summary = build_session_summary(self.indexer, sid)
        self.indexer.finalize_session(
            sid,
            total_frames=len(frames_batch),
            status="completed",
            summary_text=summary.one_paragraph,
        )
        return ProcessingReport(
            session_id=sid,
            frames_processed=len(frames_batch),
            events_count=len(events_batch),
            alerts_count=len(alerts_batch),
            vlm_ok_frames=vlm_ok,
            vlm_unavailable_frames=vlm_unavail,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            summary_one_sentence=summary.one_sentence,
            summary_one_paragraph=summary.one_paragraph,
        )

    def process_simulated_frames(
        self,
        frames: list[SimulatedFrameInput],
        session_id: str | None = None,
        source_name: str = "simulated_patrol",
        telemetry_stream: list[TelemetryRecord] | None = None,
    ) -> ProcessingReport:
        """Process a sequence of simulated text-described frames as a reliable fallback."""
        if not frames:
            raise VideoProcessingError("Simulated frame sequence cannot be empty")

        started = time.perf_counter()
        ordered = sorted(frames, key=lambda f: f.timestamp)
        sid = session_id or f"sim-{uuid.uuid4().hex[:8]}"
        start_ts = ordered[0].timestamp
        duration = max(1.0, ordered[-1].timestamp - start_ts + 1.0)

        default_tel = (
            telemetry_stream
            if telemetry_stream is not None
            else simulate_telemetry_stream(
                start_timestamp=start_ts,
                duration_seconds=duration,
                sample_interval_seconds=1.0,
                config=self.rules_config,
            )
        )

        self.indexer.create_session(
            session_id=sid,
            source_type="simulated",
            source_name=source_name,
            created_at=time.time(),
            base_timestamp=start_ts,
        )

        linker = CrossFrameEntityLinker()
        alert_engine = SecurityAlertEngine(self.rules_config)
        frames_batch: list[FrameRecord] = []
        events_batch: list[SecurityEvent] = []
        alerts_batch: list[SecurityAlert] = []

        for idx, item in enumerate(ordered):
            frame_id = f"{sid}-f{idx:05d}"
            raw_objs = item.objects if item.objects else extract_objects_from_text(item.description)
            linked_objects = linker.link_semantic_objects(
                raw_objs,
                timestamp=item.timestamp,
                zone=item.zone,
                frame_id=frame_id,
            )

            if item.telemetry is not None:
                tel, delta_sec = item.telemetry, 0.0
            else:
                tel, delta_sec = associate_telemetry(
                    item.timestamp,
                    default_tel,
                    max_delta_seconds=self.rules_config.max_association_delta_seconds,
                )
                if tel is not None:
                    tel = tel.model_copy(update={"zone": item.zone})

            sec_events, sec_alerts = alert_engine.evaluate_frame(
                session_id=sid,
                frame_id=frame_id,
                timestamp=item.timestamp,
                zone=item.zone,
                objects=linked_objects,
                spatial_events=[],
            )

            record = FrameRecord(
                frame_id=frame_id,
                session_id=sid,
                frame_number=idx,
                timestamp=item.timestamp,
                description=item.description,
                vlm_status="simulated",
                vlm_error=None,
                detected_objects=linked_objects,
                zone=item.zone,
                telemetry=tel,
                telemetry_delta_sec=delta_sec,
                event_refs=[e.event_id for e in sec_events],
            )
            frames_batch.append(record)
            events_batch.extend(sec_events)
            alerts_batch.extend(sec_alerts)

        self.indexer.persist_session_batch(frames_batch, events_batch, alerts_batch)
        summary = build_session_summary(self.indexer, sid)
        self.indexer.finalize_session(
            sid,
            total_frames=len(ordered),
            status="completed",
            summary_text=summary.one_paragraph,
        )
        return ProcessingReport(
            session_id=sid,
            frames_processed=len(ordered),
            events_count=len(events_batch),
            alerts_count=len(alerts_batch),
            vlm_ok_frames=0,
            vlm_unavailable_frames=0,
            elapsed_seconds=round(time.perf_counter() - started, 3),
            summary_one_sentence=summary.one_sentence,
            summary_one_paragraph=summary.one_paragraph,
        )
