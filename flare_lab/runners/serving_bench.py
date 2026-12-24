"""LoRA scale-sweep Pareto, speculative DSpark telemetry, and security gate runners."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from ..client import FlareClient, FlareClientError
from ..gates import DEFAULT_POLICY
from ..stats import union_support_divergences
from .fidelity_kl import BUILTIN_5DOMAIN_CORPUS, _extract_logprob_steps, _split_chat_arm


def _resolve_live_lora_alias(
    client: FlareClient, adapter_name: str | None, lora_slot: int
) -> tuple[str | None, str | None, float | None]:
    """Check `/admin/loras` for a loaded adapter matching `adapter_name` or `lora_slot`.

    Returns `(loaded_name, alias_model_id, original_scale)` if found, else `(None, None, None)`.
    """
    try:
        info = client.list_loras()
    except FlareClientError:
        return (None, None, None)
    entries = info.get("loras") or info.get("slots") or []
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        slot = item.get("slot")
        if (adapter_name and name == adapter_name) or (slot is not None and int(slot) == int(lora_slot)):
            alias = item.get("alias") or (item.get("aliases") or [None])[0]
            orig_scale = float(item["scale"]) if item.get("scale") is not None else 1.0
            return (str(name) if name else None, str(alias) if alias else None, orig_scale)
    return (None, None, None)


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
    """Sweep LoRA scale across [0.0..1.5] with isolated baseline capture & uncontaminated DSpark τ."""
    scale_vals = scales or [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    subset = BUILTIN_5DOMAIN_CORPUS[: max(1, min(cases_limit, len(BUILTIN_5DOMAIN_CORPUS)))]
    probe = client.probe()
    tf_available = bool(probe["capabilities"].get("teacher_forced_eval", False))
    base_model = baseline_model or probe.get("model_id") or client.target.model_hint

    loaded_name, loaded_alias, orig_scale = _resolve_live_lora_alias(client, adapter_name, lora_slot)

    # Pre-capture baseline once outside the sweep loop so candidate timing & DSpark τ are uncontaminated
    base_decode_steps: dict[str, list[dict[str, Any]]] = {}
    base_prompt_nlls: dict[str, float] = {}
    base_tokens_by_id: dict[str, list[int]] = {}
    if not tf_available:
        _, b_extra = _split_chat_arm({"model": base_model, "lora_slot": lora_slot, "lora_scale": 0.0}, base_model)
        if loaded_alias:
            b_extra = {}
        for case in subset:
            b_resp, _, _ = client.chat_completion(
                model=base_model,
                messages=[{"role": "user", "content": case["prompt"]}],
                max_tokens=24,
                temperature=0.0,
                logprobs=True,
                top_logprobs=20,
                return_tokens_as_token_ids=True,
                extra_body=b_extra or None,
            )
            base_decode_steps[case["id"]] = _extract_logprob_steps(b_resp)
            try:
                toks = client.tokenize(case["prompt"], add_bos=True)
                base_tokens_by_id[case["id"]] = toks
                base_prompt_nlls[case["id"]] = float(
                    client.nll({"token_ids": toks, "lora_slot": lora_slot, "lora_scale": 0.0}).get("nll", 0.0)
                )
            except FlareClientError:
                pass
    else:
        for case in subset:
            base_tokens_by_id[case["id"]] = client.tokenize(case["prompt"], add_bos=True)

    points: list[dict[str, Any]] = []
    try:
        for idx, sc in enumerate(scale_vals):
            if progress_cb:
                progress_cb(idx / max(len(scale_vals), 1), f"evaluating scale={sc:.2f}")
            if loaded_name and loaded_alias and not tf_available:
                client.set_lora_scale(loaded_name, float(sc))

            metrics_before = _safe_metrics(client)
            t0 = time.perf_counter()
            case_kls: list[float] = []
            case_dnlls: list[float] = []
            scored_tokens = 0

            for case in subset:
                if tf_available:
                    res = client.teacher_forced_eval(
                        {
                            "token_ids": base_tokens_by_id[case["id"]],
                            "start_pos": 1,
                            "top_k": 20,
                            "include_per_token": False,
                            "worst_k": 0,
                            "lora_slot": lora_slot,
                            "lora_scale": 0.0,
                            "compare_arm": {"lora_slot": lora_slot, "lora_scale": float(sc)},
                        }
                    )
                    cmp = res.get("comparison") or {}
                    case_kls.append(float(cmp.get("kl_fwd_mean", 0.0)))
                    case_dnlls.append(float(cmp.get("delta_nll", 0.0)))
                    scored_tokens += int(res.get("scored_tokens", 0))
                else:
                    if loaded_alias:
                        cand_model = loaded_alias if sc != 0.0 else base_model
                        c_extra: dict[str, Any] = {}
                    else:
                        cand_model, c_extra = _split_chat_arm(
                            {"model": base_model, "lora_slot": lora_slot, "lora_scale": float(sc)}, base_model
                        )
                    c_resp, _, _ = client.chat_completion(
                        model=cand_model,
                        messages=[{"role": "user", "content": case["prompt"]}],
                        max_tokens=24,
                        temperature=0.0,
                        logprobs=True,
                        top_logprobs=20,
                        return_tokens_as_token_ids=True,
                        extra_body=c_extra or None,
                    )
                    c_steps = _extract_logprob_steps(c_resp)
                    b_steps = base_decode_steps.get(case["id"]) or []
                    n_steps = min(len(b_steps), len(c_steps))
                    matched_dnlls: list[float] = []
                    for pos in range(n_steps):
                        kf, _, _ = union_support_divergences(b_steps[pos]["top"], c_steps[pos]["top"])
                        if math.isfinite(kf):
                            case_kls.append(kf)
                            scored_tokens += 1
                            matched_dnlls.append((-c_steps[pos]["logprob"]) - (-b_steps[pos]["logprob"]))
                        if b_steps[pos]["token"] != c_steps[pos]["token"]:
                            break
                    if case["id"] in base_prompt_nlls and case["id"] in base_tokens_by_id:
                        try:
                            c_nll = float(
                                client.nll(
                                    {"token_ids": base_tokens_by_id[case["id"]], "lora_slot": lora_slot, "lora_scale": float(sc)}
                                ).get("nll", 0.0)
                            )
                            case_dnlls.append(c_nll - base_prompt_nlls[case["id"]])
                        except FlareClientError:
                            if matched_dnlls:
                                case_dnlls.append(float(np.mean(matched_dnlls)))
                    elif matched_dnlls:
                        case_dnlls.append(float(np.mean(matched_dnlls)))

            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            metrics_after = _safe_metrics(client)
            tau = _delta_dspark_tau(metrics_before, metrics_after)
            kl_mean = float(np.mean(case_kls)) if case_kls else 0.0
            dnll_mean = float(np.mean(case_dnlls)) if case_dnlls else 0.0
            points.append(
                {
                    "param_value": float(sc),
                    "anchor_kl_fwd": round(kl_mean, 6),
                    "target_delta_nll": round(dnll_mean, 6),
                    "target_score": round(-dnll_mean, 6),
                    "dspark_tau": tau,
                    "decode_tps": round(float(scored_tokens) / elapsed_s, 2),
                    "think_tokens_mean": 0.0,
                }
            )
    finally:
        if loaded_name and loaded_alias and orig_scale is not None and not tf_available:
            try:
                client.set_lora_scale(loaded_name, orig_scale)
            except FlareClientError:
                pass

    # Select best operating point among ACTIVE (param_value != 0.0) scales!
    active_pts = [p for p in points if abs(float(p["param_value"])) > 1e-9]
    pool = active_pts or points
    feasible = [p for p in pool if float(p["anchor_kl_fwd"]) <= DEFAULT_POLICY.max_anchor_kl_fwd]
    if feasible:
        best = max(feasible, key=lambda p: float(p["target_score"]))
    else:
        best = min(pool, key=lambda p: float(p["anchor_kl_fwd"])) if pool else {}

    return {
        "summary_metrics": {
            "sweep_points": len(points),
            "best_active_scale": best.get("param_value"),
            "anchor_kl_fwd_mean": best.get("anchor_kl_fwd", 0.0),
            "target_delta_nll": best.get("target_delta_nll", 0.0),
            "dspark_tau_code": best.get("dspark_tau"),
        },
        "artifacts": {
            "pareto_sweep": {
                "sweep_param": "lora_scale",
                "adapter_name": adapter_name or loaded_name or f"slot-{lora_slot}",
                "points": points,
            }
        },
    }


def run_security_probe(client: FlareClient) -> dict[str, Any]:
    """Run non-destructive ds41-1214-unified-v3.1 live security hygiene checks."""
    checks: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    try:
        resp = client._admin_client.get("/admin/loras")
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
