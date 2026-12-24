"""Thin FastAPI application serving FlareLab API v1, WebSocket job streams, and static SPA."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .client import FlareClient
from .config import LabConfig, load_config
from .export.report_builder import export_report
from .jobs import JobManager
from .ledger import RunLedger


class BaselineBody(BaseModel):
    is_baseline: bool = True


class JobSubmitBody(BaseModel):
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)


class ReportExportBody(BaseModel):
    run_ids: list[str] = Field(min_length=1)
    title: str = "FlareLab Experiment Report"
    format: str = Field(default="markdown", pattern="^(markdown|html)$")
    public_sanitize: bool = True


def create_app(config: LabConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    ledger = RunLedger(cfg.db_path, cfg.artifacts_dir)
    jobs = JobManager(cfg, ledger)
    probe_cache: dict[str, dict[str, Any]] = {}

    app = FastAPI(title="FlareLab", version=__version__)
    app.state.config = cfg
    app.state.ledger = ledger
    app.state.jobs = jobs

    @app.get("/api/v1/health")
    def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "db_runs": ledger.count_runs(),
            "targets": len(cfg.targets),
            "active_jobs": jobs.active_count(),
        }

    @app.get("/api/v1/targets")
    def get_targets() -> dict[str, Any]:
        items = []
        for alias, t in cfg.targets.items():
            d = t.public_dict()
            d["last_probe"] = probe_cache.get(alias)
            items.append(d)
        return {"targets": items}

    @app.post("/api/v1/targets/{alias}/probe")
    def post_probe_target(alias: str) -> dict[str, Any]:
        target = cfg.targets.get(alias)
        if not target:
            raise HTTPException(status_code=404, detail=f"Target '{alias}' not configured")
        with FlareClient(target) as client:
            result = client.probe()
        probe_cache[alias] = result
        return result

    @app.get("/api/v1/dashboard/overview")
    def get_overview() -> dict[str, Any]:
        return ledger.dashboard_overview()

    @app.get("/api/v1/runs")
    def get_runs(
        campaign: str | None = Query(default=None),
        suite: str | None = Query(default=None),
        hardware: str | None = Query(default=None),
        tag: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> dict[str, Any]:
        return {
            "runs": ledger.list_runs(
                campaign=campaign, suite=suite, hardware=hardware, tag=tag, limit=limit
            )
        }

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = ledger.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return run

    @app.post("/api/v1/runs/{run_id}/baseline")
    def post_baseline(run_id: str, body: BaselineBody) -> dict[str, Any]:
        updated = ledger.set_baseline(run_id, body.is_baseline)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return updated

    @app.delete("/api/v1/runs/{run_id}")
    def delete_run(run_id: str) -> dict[str, Any]:
        if not ledger.delete_run(run_id):
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return {"deleted": True, "run_id": run_id}

    @app.get("/api/v1/compare")
    def get_compare(baseline: str = Query(...), candidate: str = Query(...)) -> dict[str, Any]:
        cmp = ledger.compare_runs(baseline, candidate)
        if not cmp:
            raise HTTPException(status_code=404, detail="Baseline or candidate run not found")
        return cmp

    @app.get("/api/v1/jobs")
    def get_jobs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"jobs": ledger.list_jobs(limit=limit)}

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = ledger.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job

    @app.post("/api/v1/jobs")
    def post_job(body: JobSubmitBody) -> dict[str, Any]:
        return jobs.submit(body.kind, body.params)

    @app.websocket("/api/v1/jobs/{job_id}/stream")
    async def ws_job_stream(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        existing = ledger.get_job(job_id)
        if not existing:
            await websocket.send_json({"level": "error", "message": "Job not found", "status": "failed"})
            await websocket.close()
            return
        for line in existing.get("logs") or []:
            await websocket.send_json(line)
        if existing["status"] in ("completed", "failed"):
            await websocket.close()
            return

        loop = asyncio.get_running_loop()
        q = jobs.subscribe(job_id, loop)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=20.0)
                    await websocket.send_json(event)
                    if event.get("status") in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    await websocket.send_json({"level": "keepalive", "status": "running"})
        except WebSocketDisconnect:
            pass
        finally:
            jobs.unsubscribe(job_id, q)

    @app.post("/api/v1/reports/export")
    def post_report_export(body: ReportExportBody) -> dict[str, Any]:
        selected = []
        for rid in body.run_ids:
            run = ledger.get_run(rid)
            if not run:
                raise HTTPException(status_code=404, detail=f"Run '{rid}' not found")
            selected.append(run)
        return export_report(
            selected,
            title=body.title,
            fmt=body.format,
            public_sanitize=body.public_sanitize,
        )

    # Mount static SPA from frontend/dist if built
    dist_dir = cfg.frontend_dist_dir
    if dist_dir and dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_file = dist_dir / "index.html"

        @app.get("/", include_in_schema=False)
        def serve_root() -> Any:
            if index_file.is_file():
                return FileResponse(str(index_file))
            return JSONResponse({"status": "ok", "message": "Frontend not built yet"})

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> Any:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = (dist_dir / full_path).resolve()
            if str(candidate).startswith(str(dist_dir.resolve())) and candidate.is_file():
                return FileResponse(str(candidate))
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="Not found")

    return app
