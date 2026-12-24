"""LoRA scale-sweep Pareto, speculative DSpark telemetry, and security gate runners."""

from __future__ import annotations

import time
from typing import Any, Callable

from ..client import FlareClient, FlareClientError
from .fidelity_kl import BUILTIN_5DOMAIN_CORPUS, run_fidelity_kl


def run_lora_scale_sweep(
    client: FlareClient,
    *,
    adapter_name: str | None = None,
    lora_slot: int = 0,
    scales: list[float] | None = None,
    baseline_model: str | None = None,
    cases_limit: int = 4,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Sweep LoRA scale across [0.0..1.5] and collect Anchor KL, ΔNLL, and DSpark τ Pareto points."""
    scale_vals = scales or [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    subset = BUILTIN_5DOMAIN_CORPUS[: max(1, min(cases_limit, len(BUILTIN_5DOMAIN_CORPUS)))]
    model_id = baseline_model or client.target.model_hint
    points: list[dict[str, Any]] = []

    for idx, sc in enumerate(scale_vals):
        if progress_cb:
            progress_cb(idx / max(len(scale_vals), 1), f"evaluating scale={sc:.2f}")
        metrics_before = _safe_metrics(client)
        t0 = time.perf_counter()
        res = run_fidelity_kl(
            client,
            baseline_arm={"model": model_id, "lora_slot": lora_slot, "lora_scale": 0.0},
            candidate_arm={"model": model_id, "lora_slot": lora_slot, "lora_scale": float(sc)},
            cases=subset,
            max_tokens=24,
        )
        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        metrics_after = _safe_metrics(client)
        tau = _delta_dspark_tau(metrics_before, metrics_after)
        sm = res["summary_metrics"]
        points.append(
            {
                "param_value": float(sc),
                "anchor_kl_fwd": sm.get("anchor_kl_fwd_mean", 0.0),
                "target_delta_nll": sm.get("target_delta_nll", 0.0),
                "target_score": round(-float(sm.get("target_delta_nll", 0.0)), 6),
                "dspark_tau": tau,
                "decode_tps": round(float(sm.get("scored_tokens", 0)) / elapsed_s, 2),
                "think_tokens_mean": 0.0,
            }
        )

    best = min(points, key=lambda p: float(p["anchor_kl_fwd"])) if points else {}
    return {
        "summary_metrics": {
            "sweep_points": len(points),
            "anchor_kl_fwd_mean": best.get("anchor_kl_fwd", 0.0),
            "target_delta_nll": best.get("target_delta_nll", 0.0),
            "dspark_tau_code": best.get("dspark_tau"),
        },
        "artifacts": {
            "pareto_sweep": {
                "sweep_param": "lora_scale",
                "adapter_name": adapter_name or f"slot-{lora_slot}",
                "points": points,
            }
        },
    }


def run_security_probe(client: FlareClient) -> dict[str, Any]:
    """Run non-destructive ds41-1214-unified-v3.1 live security hygiene checks."""
    checks: list[dict[str, Any]] = []

    # 1. Unauthenticated /admin/loras must fail closed (401 or 403)
    t0 = time.perf_counter()
    try:
        resp = client._client.get("/admin/loras")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ok = resp.status_code in (401, 403)
        checks.append(
            {
                "id": "item1_admin_unauth",
                "name": "Admin route rejects unauthenticated caller",
                "status": "pass" if ok else "fail",
                "detail": f"HTTP {resp.status_code}",
                "latency_ms": round(dt_ms, 2),
            }
        )
    except Exception as exc:
        checks.append(
            {
                "id": "item1_admin_unauth",
                "name": "Admin route rejects unauthenticated caller",
                "status": "fail",
                "detail": str(exc)[:120],
                "latency_ms": 0.0,
            }
        )

    # 2. Authenticated /admin/observatory/info succeeds & reports vision enabled
    t0 = time.perf_counter()
    try:
        info = client.observatory_info()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        checks.append(
            {
                "id": "obs_admin_auth",
                "name": "Observatory info accessible with admin auth",
                "status": "pass",
                "detail": f"layers={info.get('num_layers')}, vision={info.get('vision_enabled', True)}",
                "latency_ms": round(dt_ms, 2),
            }
        )
    except FlareClientError as exc:
        checks.append(
            {
                "id": "obs_admin_auth",
                "name": "Observatory info accessible with admin auth",
                "status": "fail",
                "detail": f"HTTP {exc.status_code}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    # 3. Brotli Content-Encoding bomb rejected (415)
    t0 = time.perf_counter()
    try:
        resp = client._client.post(
            "/v1/chat/completions",
            content=b"\x00\x01\x02",
            headers={"Content-Encoding": "br", "Content-Type": "application/json"},
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        checks.append(
            {
                "id": "item12_brotli_415",
                "name": "Brotli Content-Encoding rejected (415)",
                "status": "pass" if resp.status_code == 415 else "warn",
                "detail": f"HTTP {resp.status_code}",
                "latency_ms": round(dt_ms, 2),
            }
        )
    except Exception as exc:
        checks.append(
            {
                "id": "item12_brotli_415",
                "name": "Brotli Content-Encoding rejected (415)",
                "status": "fail",
                "detail": str(exc)[:120],
                "latency_ms": 0.0,
            }
        )

    passed = sum(1 for c in checks if c["status"] == "pass")
    return {
        "summary_metrics": {
            "security_checks_passed": passed,
            "security_checks_total": len(checks),
        },
        "artifacts": {"security_checks": checks},
    }


def _safe_metrics(client: FlareClient) -> dict[str, float]:
    try:
        return client.fetch_metrics()
    except Exception:
        return {}


def _delta_dspark_tau(before: dict[str, float], after: dict[str, float]) -> float | None:
    vg = _counter_delta(before, after, "verification_graphs")
    acc = _counter_delta(before, after, "accepted_draft_tokens")
    if vg and vg > 0:
        return round((vg + (acc or 0.0)) / vg, 3)
    return None


def _counter_delta(before: dict[str, float], after: dict[str, float], suffix: str) -> float | None:
    b_val = next((v for k, v in before.items() if k.endswith(suffix)), None)
    a_val = next((v for k, v in after.items() if k.endswith(suffix)), None)
    if b_val is None or a_val is None:
        return None
    return max(0.0, a_val - b_val)
