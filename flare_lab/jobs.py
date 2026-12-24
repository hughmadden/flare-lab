"""Background experiment job manager with SQLite persistence, path confinement, and WS streaming."""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .client import FlareClient
from .config import LabConfig, resolve_confined_path
from .ledger import RunLedger, now_aedt_iso
from .runners.calibration_lav import run_decision_calibration
from .runners.canary_pyramid import run_tier0_canary_loop
from .runners.causal import run_matched_norm_knockout
from .runners.fidelity_kl import run_fidelity_kl
from .runners.ingest import ingest_receipt_file
from .runners.layer_drift import apply_ccf_lora_surgery, run_layer_drift
from .runners.serving_bench import run_lora_scale_sweep, run_security_probe
from .runners.surgery import compress_lora_svd, merge_loras_orthogonal
from .runners.weight_audit import inspect_lora_safetensors


class JobManager:
    """Executes bounded FlareLab experiment jobs in a worker pool and streams logs."""

    def __init__(self, config: LabConfig, ledger: RunLedger, *, max_workers: int = 2) -> None:
        self.config = config
        self.ledger = ledger
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="flare-lab-job")
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            remaining = [(lp, sq) for lp, sq in subs if sq is not q]
            if remaining:
                self._subscribers[job_id] = remaining
            else:
                self._subscribers.pop(job_id, None)

    def _emit(
        self,
        job_id: str,
        *,
        level: str,
        message: str,
        progress: float,
        status: str | None = None,
        run_id: str | None = None,
        error: str | None = None,
    ) -> None:
        event = {
            "ts": now_aedt_iso(),
            "level": level,
            "message": message,
            "progress": round(float(progress), 4),
            "status": status or "running",
            "run_id": run_id,
            "error": error,
        }
        self.ledger.update_job(
            job_id,
            status=status,
            progress=progress,
            run_id=run_id,
            error=error,
            log_line=event,
        )
        with self._lock:
            targets = list(self._subscribers.get(job_id, []))
        for loop, q in targets:
            try:
                loop.call_soon_threadsafe(_safe_put, q, event)
            except RuntimeError:
                pass

    def submit(self, kind: str, params: dict[str, Any]) -> dict[str, Any]:
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        job = self.ledger.create_job(job_id, kind, params)
        with self._lock:
            self._active.add(job_id)
        self._pool.submit(self._run_job, job_id, kind, dict(params))
        return job

    def _get_target(self, params: dict[str, Any]) -> FlareClient:
        alias = str(params.get("target") or "").strip()
        if not alias or alias not in self.config.targets:
            raise ValueError(f"Unknown target alias '{alias}'. Configured: {sorted(self.config.targets)}")
        return FlareClient(self.config.targets[alias])

    def _resolve_local_file(self, raw_path: Any, label: str) -> Path:
        if not raw_path:
            raise ValueError(f"Missing required parameter '{label}'")
        return resolve_confined_path(str(raw_path), self.config.effective_allowed_dirs())

    def _resolve_output_path(
        self,
        raw_path: Any,
        label: str,
        *,
        require_safetensors: bool = False,
    ) -> Path:
        """Confine output paths inside `allowed_local_dirs` while protecting SQLite ledger & artifacts."""
        candidate = self._resolve_local_file(raw_path, label)
        db_path = self.config.db_path.expanduser().resolve()
        artifacts_dir = self.config.artifacts_dir.expanduser().resolve()
        protected_db_files = {
            db_path,
            db_path.with_name(db_path.name + "-wal"),
            db_path.with_name(db_path.name + "-shm"),
            db_path.with_name(db_path.name + "-journal"),
        }
        if candidate in protected_db_files:
            raise PermissionError(f"Refusing to write '{label}' over FlareLab ledger database")
        if candidate.is_relative_to(artifacts_dir):
            raise PermissionError(f"Refusing to write '{label}' inside FlareLab artifacts_dir")
        if require_safetensors:
            if candidate.suffix.lower() != ".safetensors":
                raise ValueError(f"'{label}' must end with '.safetensors', got '{candidate.name}'")
        else:
            if db_path.is_relative_to(candidate) or artifacts_dir.is_relative_to(candidate):
                raise PermissionError(
                    f"Output directory '{label}' must not overlap FlareLab ledger or artifacts_dir"
                )
        return candidate

    def _run_job(self, job_id: str, kind: str, params: dict[str, Any]) -> None:
        try:
            self._emit(job_id, level="info", message=f"Starting job '{kind}'", progress=0.05, status="running")

            def progress_cb(frac: float, msg: str) -> None:
                self._emit(job_id, level="info", message=msg, progress=min(0.95, max(0.05, frac)))

            campaign = str(params.get("campaign") or "default")
            title = str(params.get("title") or f"{kind} run")
            tags = [str(t) for t in (params.get("tags") or [kind])]

            if kind == "inspect_lora":
                adapter_path = self._resolve_local_file(params.get("adapter_path"), "adapter_path")
                runtime_scale = float(params.get("lora_scale", 1.0) if params.get("lora_scale") is not None else 1.0)
                res = inspect_lora_safetensors(
                    adapter_path,
                    adapter_name=params.get("adapter_name"),
                    runtime_scale=runtime_scale,
                    max_file_bytes=self.config.max_local_file_bytes,
                )
                run = self.ledger.record_run(
                    campaign=campaign,
                    suite="lora_svd",
                    title=title or f"Static LoRA SVD ({res['adapter_name']})",
                    target={
                        "endpoint_alias": "offline",
                        "hardware_class": "CPU-Offline",
                        "model_id": str(params.get("model_id") or "DeepSeek-V4.1-Flash-1214"),
                        "core_id": "static-weights",
                        "vision_enabled": True,
                        "reasoning_mode": "n/a",
                        "reasoning_effort": "n/a",
                    },
                    intervention={
                        "kind": "lora_static_audit",
                        "adapter_name": res["adapter_name"],
                        "adapter_digest": res["adapter_digest"],
                        "lora_scale": runtime_scale,
                    },
                    summary_metrics=res["summary_metrics"],
                    artifacts=res["artifacts"],
                    tags=tags,
                )
            elif kind == "ccf_surgery":
                adapter_path = self._resolve_local_file(params.get("adapter_path"), "adapter_path")
                out_raw = params.get("output_path") or str(
                    self.config.data_dir / "ccf_outputs" / f"{adapter_path.stem}-ccf.safetensors"
                )
                output_path = self._resolve_output_path(out_raw, "output_path", require_safetensors=True)
                lambda_reg = float(params.get("lambda_reg", 0.5))
                cov_by_layer: dict[int, np.ndarray] = {}
                raw_cov = params.get("cov_anchor_by_layer")
                if isinstance(raw_cov, dict):
                    for k, mat in raw_cov.items():
                        cov_by_layer[int(k)] = np.asarray(mat, dtype=np.float64)
                cov_target_by_layer: dict[int, np.ndarray] | None = None
                raw_target_cov = params.get("cov_target_by_layer")
                if isinstance(raw_target_cov, dict):
                    cov_target_by_layer = {
                        int(k): np.asarray(mat, dtype=np.float64)
                        for k, mat in raw_target_cov.items()
                    }
                proj_covs: dict[str, tuple[np.ndarray, np.ndarray | None]] | None = None
                raw_proj_covs = params.get("proj_covs")
                if isinstance(raw_proj_covs, dict):
                    proj_covs = {}
                    for pk, pv in raw_proj_covs.items():
                        if not isinstance(pv, (list, tuple)) or len(pv) != 2:
                            raise ValueError(
                                f"proj_covs['{pk}'] must be a 2-element [anchor_cov, target_cov_or_null]"
                            )
                        sa_mat = np.asarray(pv[0], dtype=np.float64)
                        st_mat = np.asarray(pv[1], dtype=np.float64) if pv[1] is not None else None
                        proj_covs[str(pk)] = (sa_mat, st_mat)
                res = apply_ccf_lora_surgery(
                    adapter_path,
                    output_path,
                    cov_anchor_by_layer=cov_by_layer,
                    cov_target_by_layer=cov_target_by_layer,
                    proj_covs=proj_covs,
                    lambda_reg=lambda_reg,
                    max_file_bytes=self.config.max_local_file_bytes,
                )
                run = self.ledger.record_run(
                    campaign=campaign,
                    suite="ccf_surgery",
                    title=title or f"CCF Surgery ({adapter_path.stem})",
                    target={
                        "endpoint_alias": "offline",
                        "hardware_class": "CPU-Offline",
                        "model_id": str(params.get("model_id") or "DeepSeek-V4.1-Flash-1214"),
                        "core_id": "ccf-surgery",
                        "vision_enabled": True,
                        "reasoning_mode": "n/a",
                        "reasoning_effort": "n/a",
                    },
                    intervention={
                        "kind": "ccf_surgery",
                        "adapter_name": adapter_path.stem,
                        "lora_scale": 1.0,
                    },
                    summary_metrics={
                        "ccf_energy_retained": res["mean_energy_retained"],
                        "ccf_anchor_var_ratio": res["mean_anchor_variance_ratio"],
                        "ccf_layers_filtered": len(res["layers_filtered"]),
                    },
                    artifacts={"ccf_preview": res["artifact"]},
                    tags=tags,
                )
            elif kind == "surgery_compress_lora":
                adapter_path = self._resolve_local_file(params.get("adapter_path"), "adapter_path")
                rank = int(params.get("rank", 16))
                out_raw = params.get("out_dir") or str(
                    self.config.data_dir / "surgery_outputs" / f"{adapter_path.stem}-r{rank}-{job_id}"
                )
                out_dir = self._resolve_output_path(out_raw, "out_dir", require_safetensors=False)
                raw_rank_map = params.get("rank_map")
                rank_map = (
                    {str(k): int(v) for k, v in raw_rank_map.items()}
                    if isinstance(raw_rank_map, dict)
                    else None
                )
                max_frob = float(params.get("max_frob", 0.28))
                pad_to_max_rank = bool(params.get("pad_to_max_rank", False))
                progress_cb(0.25, f"compressing LoRA via thin-QR SVD (rank={rank})")
                res = compress_lora_svd(
                    adapter_path,
                    out_dir,
                    rank=rank,
                    rank_map=rank_map,
                    max_frob=max_frob,
                    pad_to_max_rank=pad_to_max_rank,
                    max_file_bytes=self.config.max_local_file_bytes,
                )
                run = self.ledger.record_run(
                    campaign=campaign,
                    suite="surgery_compress_lora",
                    title=title or f"SVD Compress LoRA ({out_dir.name})",
                    target={
                        "endpoint_alias": "offline",
                        "hardware_class": "CPU-Offline",
                        "model_id": str(params.get("model_id") or "DeepSeek-V4.1-Flash-1214"),
                        "core_id": "surgery-svd",
                        "vision_enabled": True,
                        "reasoning_mode": "n/a",
                        "reasoning_effort": "n/a",
                    },
                    intervention={
                        "kind": "surgery_compress_lora",
                        "adapter_name": out_dir.name,
                        "lora_scale": 1.0,
                        "rank": rank,
                        "pad_to_max_rank": pad_to_max_rank,
                    },
                    summary_metrics=res["summary_metrics"],
                    artifacts=res["artifacts"],
                    tags=tags,
                )
            elif kind == "surgery_merge_loras":
                raw_paths = params.get("adapter_paths")
                if not isinstance(raw_paths, list) or len(raw_paths) < 2:
                    raise ValueError("'adapter_paths' must be a list of at least 2 adapter paths")
                resolved_paths = [
                    self._resolve_local_file(p, f"adapter_paths[{idx}]")
                    for idx, p in enumerate(raw_paths)
                ]
                out_raw = params.get("out_dir") or str(
                    self.config.data_dir / "surgery_outputs" / f"merged-{job_id}"
                )
                out_dir = self._resolve_output_path(out_raw, "out_dir", require_safetensors=False)
                raw_weights = params.get("weights")
                weights = (
                    [float(w) for w in raw_weights]
                    if isinstance(raw_weights, list)
                    else [1.0] * len(resolved_paths)
                )
                target_rank = int(params.get("target_rank", 32))
                oplora_eta = float(params.get("oplora_eta", 0.85))
                max_frob = float(params.get("max_frob", 0.28))
                primary_protect_k = (
                    int(params["primary_protect_k"])
                    if params.get("primary_protect_k") is not None
                    else None
                )
                rho_threshold = float(params.get("rho_threshold", 0.0))
                progress_cb(0.25, f"merging {len(resolved_paths)} LoRAs via thin-QR OPLoRA/TSV-M")
                res = merge_loras_orthogonal(
                    resolved_paths,
                    weights,
                    out_dir,
                    target_rank=target_rank,
                    oplora_eta=oplora_eta,
                    max_frob=max_frob,
                    primary_protect_k=primary_protect_k,
                    rho_threshold=rho_threshold,
                    max_file_bytes=self.config.max_local_file_bytes,
                )
                run = self.ledger.record_run(
                    campaign=campaign,
                    suite="surgery_merge_loras",
                    title=title or f"Orthogonal LoRA Merge ({out_dir.name})",
                    target={
                        "endpoint_alias": "offline",
                        "hardware_class": "CPU-Offline",
                        "model_id": str(params.get("model_id") or "DeepSeek-V4.1-Flash-1214"),
                        "core_id": "surgery-merge",
                        "vision_enabled": True,
                        "reasoning_mode": "n/a",
                        "reasoning_effort": "n/a",
                    },
                    intervention={
                        "kind": "surgery_merge_loras",
                        "adapter_name": out_dir.name,
                        "lora_scale": 1.0,
                        "target_rank": target_rank,
                        "oplora_eta": oplora_eta,
                    },
                    summary_metrics=res["summary_metrics"],
                    artifacts=res["artifacts"],
                    tags=tags,
                )
            elif kind == "ingest":
                receipt_path = self._resolve_local_file(params.get("receipt_path"), "receipt_path")
                if receipt_path.stat().st_size > 64 * 1024 * 1024:
                    raise ValueError("Receipt JSON exceeds 64 MiB safety limit")
                run = ingest_receipt_file(
                    self.ledger,
                    receipt_path,
                    campaign=campaign,
                    title=params.get("title"),
                    hardware_class=str(params.get("hardware_class") or "unknown"),
                    model_id=str(params.get("model_id") or "DeepSeek-V4.1-Flash-1214"),
                    is_baseline=bool(params.get("is_baseline", False)),
                    tags=tags,
                )
            else:
                with self._get_target(params) as client:
                    probe = client.probe()
                    target_meta = {
                        "endpoint_alias": client.target.alias,
                        "hardware_class": client.target.hardware_class,
                        "model_id": probe.get("model_id") or client.target.model_hint,
                        "core_id": str(params.get("core_id") or ""),
                        "vision_enabled": bool(probe.get("vision_enabled", True)),
                        "reasoning_mode": str(params.get("reasoning_mode") or "thinking"),
                        "reasoning_effort": str(params.get("reasoning_effort") or "high"),
                    }
                    lora_slot = int(params.get("lora_slot", 0))
                    lora_scale = float(params.get("lora_scale", 1.0) if params.get("lora_scale") is not None else 1.0)
                    adapter_name = str(params.get("adapter_name") or f"slot-{lora_slot}")

                    if kind == "kl_eval":
                        base_arm = dict(
                            params.get("baseline_arm")
                            or {"model": target_meta["model_id"], "lora_slot": lora_slot, "lora_scale": 0.0}
                        )
                        cand_arm = dict(
                            params.get("candidate_arm")
                            or {"model": target_meta["model_id"], "lora_slot": lora_slot, "lora_scale": lora_scale}
                        )
                        res = run_fidelity_kl(
                            client,
                            baseline_arm=base_arm,
                            candidate_arm=cand_arm,
                            max_tokens=int(params.get("max_tokens", 24)),
                            progress_cb=progress_cb,
                        )
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="fidelity_kl",
                            title=title,
                            target=target_meta,
                            intervention=dict(
                                params.get("intervention")
                                or {
                                    "kind": "lora_overlay",
                                    "adapter_name": adapter_name,
                                    "lora_scale": lora_scale,
                                }
                            ),
                            corpus=res["corpus"],
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    elif kind == "scale_sweep":
                        res = run_lora_scale_sweep(
                            client,
                            adapter_name=params.get("adapter_name"),
                            lora_slot=lora_slot,
                            scales=params.get("scales"),
                            baseline_model=target_meta["model_id"],
                            cases_limit=int(params.get("cases_limit", 4)),
                            progress_cb=progress_cb,
                        )
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="scale_sweep",
                            title=title,
                            target=target_meta,
                            intervention={
                                "kind": "lora_scale_sweep",
                                "adapter_name": adapter_name,
                                "lora_scale": lora_scale,
                            },
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    elif kind == "layer_drift":
                        base_arm = dict(
                            params.get("baseline_arm") or {"lora_slot": lora_slot, "lora_scale": 0.0}
                        )
                        cand_arm = dict(
                            params.get("candidate_arm") or {"lora_slot": lora_slot, "lora_scale": lora_scale}
                        )
                        res = run_layer_drift(
                            client,
                            baseline_arm=base_arm,
                            candidate_arm=cand_arm,
                            anchor_prompts=list(
                                params.get("anchor_prompts")
                                or ["Summarize the Peace of Westphalia in two sentences."]
                            ),
                            target_prompts=list(
                                params.get("target_prompts")
                                or ["Solve step by step: what is 7^2026 mod 100?"]
                            ),
                            layers=params.get("layers"),
                            progress_cb=progress_cb,
                        )
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="layer_drift",
                            title=title,
                            target=target_meta,
                            intervention=dict(
                                params.get("intervention")
                                or {
                                    "kind": "lora_overlay",
                                    "adapter_name": adapter_name,
                                    "lora_scale": lora_scale,
                                }
                            ),
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    elif kind == "decision_calibration":
                        res = run_decision_calibration(
                            client,
                            arm=dict(params.get("arm") or {}),
                            progress_cb=progress_cb,
                        )
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="decision_calibration",
                            title=title,
                            target=target_meta,
                            intervention=dict(params.get("intervention") or {"kind": "decision_eval", "lora_scale": 0.0}),
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    elif kind == "canary_tier0":
                        res = run_tier0_canary_loop(
                            client,
                            model=str(params.get("model") or target_meta["model_id"]),
                            baseline_extra=params.get("baseline_extra"),
                            candidate_extra=params.get("candidate_extra"),
                            progress_cb=progress_cb,
                        )
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="canary_tier0",
                            title=title,
                            target=target_meta,
                            intervention=dict(params.get("intervention") or {"kind": "canary_tier0", "lora_scale": 1.0}),
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    elif kind == "knockout":
                        prompt_str = str(
                            params.get("prompt")
                            or "Solve step by step: what is 7^2026 mod 100?"
                        )
                        layer_idx = int(params.get("layer", 20))
                        hidden_dim = int(probe.get("hidden_size") or 5120)
                        raw_dir = params.get("direction")
                        if raw_dir:
                            direction = [float(x) for x in raw_dir]
                        else:
                            direction = [1.0] + [0.0] * max(hidden_dim - 1, 0)
                        res = run_matched_norm_knockout(
                            client,
                            prompt=prompt_str,
                            layer=layer_idx,
                            direction=direction,
                            target_name=str(params.get("target_name") or "direction"),
                            n_random=int(params.get("n_random", 8)),
                            seed=int(params.get("seed", 42)),
                            arm=params.get("arm"),
                            progress_cb=progress_cb,
                        )
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="knockout",
                            title=title,
                            target=target_meta,
                            intervention=dict(params.get("intervention") or {"kind": "knockout", "lora_scale": 0.0}),
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    elif kind == "security_gate":
                        res = run_security_probe(client)
                        run = self.ledger.record_run(
                            campaign=campaign,
                            suite="security_gate",
                            title=title,
                            target=target_meta,
                            intervention={"kind": "security_gate", "adapter_name": "live-probe", "lora_scale": 0.0},
                            summary_metrics=res["summary_metrics"],
                            artifacts=res["artifacts"],
                            tags=tags,
                        )
                    else:
                        raise ValueError(f"Unsupported job kind: '{kind}'")

            self._emit(
                job_id,
                level="info",
                message=f"Completed run {run['run_id']}",
                progress=1.0,
                status="completed",
                run_id=run["run_id"],
            )
        except PermissionError as exc:
            self._emit(
                job_id,
                level="error",
                message="Access denied: path outside allowed directories",
                progress=1.0,
                status="failed",
                error=str(exc),
            )
        except Exception as exc:
            self._emit(
                job_id,
                level="error",
                message=f"Job failed: {type(exc).__name__}",
                progress=1.0,
                status="failed",
                error=f"{type(exc).__name__}: {str(exc)[:240]}",
            )
        finally:
            with self._lock:
                self._active.discard(job_id)


def _safe_put(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass
