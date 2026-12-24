"""Thin FastAPI application serving FlareLab API v1, WebSocket job streams, and static SPA."""

from __future__ import annotations

import asyncio
import hmac
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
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

    def require_mutation_auth(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key")
        provided = authorization[7:].strip()
        if not hmac.compare_digest(provided, cfg.api_key):
            raise HTTPException(status_code=401, detail="Invalid Bearer API key")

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

    @app.post("/api/v1/targets/{alias}/probe", dependencies=[Depends(require_mutation_auth)])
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

    @app.post("/api/v1/runs/{run_id}/baseline", dependencies=[Depends(require_mutation_auth)])
    def post_baseline(run_id: str, body: BaselineBody) -> dict[str, Any]:
        updated = ledger.set_baseline(run_id, body.is_baseline)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return updated

    @app.delete("/api/v1/runs/{run_id}", dependencies=[Depends(require_mutation_auth)])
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

    @app.post("/api/v1/jobs", dependencies=[Depends(require_mutation_auth)])
    def post_job(body: JobSubmitBody) -> dict[str, Any]:
        return jobs.submit(body.kind, body.params)

    @app.websocket("/api/v1/jobs/{job_id}/stream")
    async def ws_job_stream(websocket: WebSocket, job_id: str) -> None:
        if cfg.api_key:
            auth = websocket.headers.get("authorization", "")
            provided = auth[7:].strip() if auth.startswith("Bearer ") else ""
            if not provided or not hmac.compare_digest(provided, cfg.api_key):
                await websocket.close(code=1008)
                return

        await websocket.accept()
        loop = asyncio.get_running_loop()
        # Subscribe BEFORE reading DB snapshot to eliminate missed terminal-event race!
        q = jobs.subscribe(job_id, loop)
        try:
            existing = await asyncio.to_thread(ledger.get_job, job_id)
            if not existing:
                await websocket.send_json({"level": "error", "message": "Job not found", "status": "failed"})
                return
            sent_count = 0
            for line in existing.get("logs") or []:
                await websocket.send_json(line)
                sent_count += 1
            if existing["status"] in ("completed", "failed"):
                if sent_count == 0 or (existing["logs"][-1].get("status") not in ("completed", "failed")):
                    await websocket.send_json(
                        {
                            "level": "info" if existing["status"] == "completed" else "error",
                            "message": f"Job {existing['status']}",
                            "progress": existing["progress"],
                            "status": existing["status"],
                            "run_id": existing["run_id"],
                            "error": existing["error"],
                        }
                    )
                return

            seen_timestamps = {(l.get("ts"), l.get("message"), l.get("status")) for l in (existing.get("logs") or [])}
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=20.0)
                    sig = (event.get("ts"), event.get("message"), event.get("status"))
                    if sig in seen_timestamps:
                        continue
                    seen_timestamps.add(sig)
                    await websocket.send_json(event)
                    if event.get("status") in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    latest = await asyncio.to_thread(ledger.get_job, job_id)
                    if latest and latest["status"] in ("completed", "failed"):
                        await websocket.send_json(
                            {
                                "level": "info" if latest["status"] == "completed" else "error",
                                "message": f"Job {latest['status']}",
                                "progress": latest["progress"],
                                "status": latest["status"],
                                "run_id": latest["run_id"],
                                "error": latest["error"],
                            }
                        )
                        break
                    await websocket.send_json({"level": "keepalive", "status": "running"})
        except WebSocketDisconnect:
            pass
        finally:
            jobs.unsubscribe(job_id, q)

    @app.post("/api/v1/reports/export", dependencies=[Depends(require_mutation_auth)])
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
        resolved_dist = dist_dir.resolve()
        assets_dir = resolved_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_file = resolved_dist / "index.html"

        @app.get("/", include_in_schema=False)
        def serve_root() -> Any:
            if index_file.is_file():
                return FileResponse(str(index_file))
            return JSONResponse({"status": "ok", "message": "Frontend not built yet"})

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> Any:
            if full_path.startswith(("api/", "assets/")):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (resolved_dist / full_path).resolve()
            if candidate.is_relative_to(resolved_dist) and candidate.is_file():
                return FileResponse(str(candidate))
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="Not found")

    return app
