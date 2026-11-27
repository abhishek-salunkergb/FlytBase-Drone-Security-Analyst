"""FastAPI service exposing video processing, multipart upload, indexing, alerts, and agent Q&A."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel

from drone_analyst import __version__
from drone_analyst.agent import DroneSecurityAgent
from drone_analyst.config import get_db_path, load_security_config, resolve_project_path
from drone_analyst.indexer import FrameIndexer
from drone_analyst.summarizer import build_session_summary
from drone_analyst.video_processor import (
    MAX_UPLOAD_BYTES,
    DroneVideoProcessor,
    SimulatedFrameInput,
    VideoProcessingError,
    default_simulated_scenario,
    save_uploaded_video_safely,
)


class ProcessVideoRequest(BaseModel):
    video_path: str = "datasets/demo/patrol_demo.mp4"
    session_id: str | None = None
    sample_every_n_frames: int = 10
    max_frames: int | None = 30
    enable_vlm: bool = False
    default_zone: str | None = None
    simulate_patrol_telemetry: bool = False


class SimulatedFramePayload(BaseModel):
    timestamp: float
    description: str
    zone: str = "main_gate"
    objects: list[dict[str, Any]] = []


class SimulateRequest(BaseModel):
    session_id: str | None = None
    use_default_scenario: bool = True
    frames: list[SimulatedFramePayload] = []


class AgentQueryRequest(BaseModel):
    question: str
    session_id: str | None = None
    conversation_id: str = "api-default"


def _report_to_dict(report: Any) -> dict[str, Any]:
    return {
        "session_id": report.session_id,
        "frames_processed": report.frames_processed,
        "events_count": report.events_count,
        "alerts_count": report.alerts_count,
        "vlm_ok_frames": report.vlm_ok_frames,
        "vlm_unavailable_frames": report.vlm_unavailable_frames,
        "elapsed_seconds": report.elapsed_seconds,
        "summary_one_sentence": report.summary_one_sentence,
        "summary_one_paragraph": report.summary_one_paragraph,
    }


def create_app(db_path: str | Path | None = None) -> FastAPI:
    resolved_db = Path(db_path) if db_path else get_db_path()
    indexer = FrameIndexer(resolved_db)
    rules_cfg = load_security_config()
    processor = DroneVideoProcessor(indexer=indexer, rules_config=rules_cfg)
    agent = DroneSecurityAgent(indexer=indexer, timezone=rules_cfg.restricted_hours_timezone)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        indexer.close()

    app = FastAPI(
        title="FlytBase Drone Security Analyst API",
        version=__version__,
        description="Independent Drone Security Analyst API: OpenCV ingestion, multipart upload, telemetry association, SQLite FTS5 indexing, deterministic alerts, and LangChain agent.",
        lifespan=lifespan,
    )
    app.state.indexer = indexer
    app.state.processor = processor
    app.state.agent = agent

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "db_path": str(resolved_db)}

    @app.get("/api/v1/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        return indexer.list_sessions()

    @app.post("/api/v1/process-video")
    def process_video(req: ProcessVideoRequest) -> dict[str, Any]:
        try:
            target = resolve_project_path(req.video_path, must_stay_within_root=True)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        try:
            report = processor.process_video(
                video_path=target,
                session_id=req.session_id,
                sample_every_n_frames=req.sample_every_n_frames,
                max_frames=req.max_frames,
                enable_vlm=req.enable_vlm,
                default_zone=req.default_zone,
                simulate_patrol_telemetry=req.simulate_patrol_telemetry,
            )
            return _report_to_dict(report)
        except VideoProcessingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/upload-video")
    async def upload_video(
        file: Annotated[UploadFile, File()],
        session_id: Annotated[str | None, Form()] = None,
        sample_every_n_frames: Annotated[int, Form(ge=1, le=120)] = 10,
        max_frames: Annotated[int | None, Form()] = 30,
        enable_vlm: Annotated[bool, Form()] = False,
        default_zone: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Uploaded file must include a filename")
        chunks: list[bytes] = []
        total_read = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > MAX_UPLOAD_BYTES:
                await file.close()
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded video exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                )
            chunks.append(chunk)
        await file.close()

        tmp_path: Path | None = None
        try:
            tmp_path = save_uploaded_video_safely(file.filename, b"".join(chunks))
            report = processor.process_video(
                video_path=tmp_path,
                session_id=session_id,
                sample_every_n_frames=sample_every_n_frames,
                max_frames=max_frames,
                enable_vlm=enable_vlm,
                default_zone=default_zone,
            )
            return _report_to_dict(report)
        except VideoProcessingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @app.post("/api/v1/simulate")
    def run_simulation(req: SimulateRequest) -> dict[str, Any]:
        try:
            if req.use_default_scenario and not req.frames:
                frames = default_simulated_scenario()
            else:
                frames = [
                    SimulatedFrameInput(
                        timestamp=f.timestamp,
                        description=f.description,
                        zone=f.zone,
                        objects=f.objects,
                    )
                    for f in req.frames
                ]
            report = processor.process_simulated_frames(frames, session_id=req.session_id)
            return {
                "session_id": report.session_id,
                "frames_processed": report.frames_processed,
                "events_count": report.events_count,
                "alerts_count": report.alerts_count,
                "elapsed_seconds": report.elapsed_seconds,
                "summary_one_sentence": report.summary_one_sentence,
                "summary_one_paragraph": report.summary_one_paragraph,
            }
        except VideoProcessingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/frames")
    def search_frames(
        q: str | None = None,
        obj: str | None = None,
        zone: str | None = None,
        event_type: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        session_id: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        frames = indexer.search_frames(
            query=q,
            obj=obj,
            start_ts=start_ts,
            end_ts=end_ts,
            zone=zone,
            event_type=event_type,
            session_id=session_id,
            limit=limit,
        )
        return [f.model_dump() for f in frames]

    @app.get("/api/v1/events")
    def search_events(
        event_type: str | None = None,
        zone: str | None = None,
        object_query: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        session_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return [
            e.model_dump()
            for e in indexer.search_events(
                event_type=event_type,
                zone=zone,
                start_ts=start_ts,
                end_ts=end_ts,
                session_id=session_id,
                object_query=object_query,
                limit=limit,
            )
        ]

    @app.get("/api/v1/telemetry")
    def get_telemetry(
        session_id: str | None = None,
        zone: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return indexer.get_telemetry(
            session_id=session_id,
            start_ts=start_ts,
            end_ts=end_ts,
            zone=zone,
            limit=limit,
        )

    @app.get("/api/v1/alerts")
    def get_alerts(
        session_id: str | None = None,
        severity: str | None = None,
        rule_name: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return [
            a.model_dump()
            for a in indexer.get_alerts(
                session_id=session_id,
                severity=severity,
                rule_name=rule_name,
                limit=limit,
            )
        ]

    @app.get("/api/v1/sessions/{session_id}/summary")
    def get_summary(session_id: str) -> dict[str, Any]:
        if indexer.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return build_session_summary(indexer, session_id).model_dump()

    @app.post("/api/v1/agent/ask")
    def ask_agent(req: AgentQueryRequest) -> dict[str, Any]:
        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        if req.session_id and indexer.get_session(req.session_id) is None:
            raise HTTPException(status_code=404, detail=f"Session '{req.session_id}' not found")
        resp = agent.ask(
            question=req.question,
            session_id=req.session_id,
            conversation_id=req.conversation_id,
        )
        return {
            "answer": resp.answer,
            "mode": resp.mode,
            "tools_called": resp.tools_called,
            "session_id": resp.session_id,
            "raw_records_count": resp.raw_records_count,
            "error": resp.error,
        }

    return app


app = create_app()
