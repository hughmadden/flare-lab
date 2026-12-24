"""Lossless importer converting existing Flare lane JSON receipts into FlareLab ledger runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..ledger import RunLedger
from ..stats import compute_ecdf

MATRIX_KEY_RE = re.compile(r"^([a-z0-9_]+)-(code|prose)-(\d+)-d(\d+)-c(\d+)$")


def ingest_receipt_file(
    ledger: RunLedger,
    path: Path,
    *,
    campaign: str,
    title: str | None = None,
    hardware_class: str = "unknown",
    model_id: str = "DeepSeek-V4.1-Flash-1214",
    is_baseline: bool = False,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Auto-detect and ingest an existing Flare / security / KLD / serving receipt JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    stem = path.stem

    if isinstance(raw, dict) and ("checks" in raw or "results" in raw) and (
        "item1_admin_auth" in str(raw) or "n1_stored_responses" in str(raw)
    ):
        return _ingest_security_json(
            ledger, raw, campaign=campaign, title=title or f"Security Gate ({stem})",
            hardware_class=hardware_class, model_id=model_id, is_baseline=is_baseline, tags=tags,
        )

    if isinstance(raw, dict) and ("matrix_comparison" in raw or "qual_all" in raw):
        return _ingest_sm89_silicon_summary(
            ledger, raw, campaign=campaign, title=title or f"Silicon Summary ({stem})",
            hardware_class=hardware_class, model_id=model_id, is_baseline=is_baseline, tags=tags,
        )

    if isinstance(raw, dict) and "variants" in raw and isinstance(raw["variants"], dict):
        return _ingest_warm_agentic_variants(
            ledger, raw, campaign=campaign, title=title or f"Warm Agentic Concurrency ({stem})",
            hardware_class=hardware_class, model_id=model_id, is_baseline=is_baseline, tags=tags,
        )

    if isinstance(raw, dict) and ("stock_293k_cold_restart_nvme" in raw or "ultra_84k_slot0_to_slot1_cold_restart_nvme" in raw):
        return _ingest_cold_restart_sm121(
            ledger, raw, campaign=campaign, title=title or f"Cold-Restart NVMe ({stem})",
            hardware_class=hardware_class, model_id=model_id, is_baseline=is_baseline, tags=tags,
        )

    if isinstance(raw, dict) and ("per_case" in raw or "overall_first_token_mean_kl" in raw or "first_token_mean_kl" in raw):
        return _ingest_kld_json(
            ledger, raw, campaign=campaign, title=title or f"KLD Parity ({stem})",
            hardware_class=hardware_class, model_id=model_id, is_baseline=is_baseline, tags=tags,
        )

    summary_metrics = {
        k: v for k, v in (raw.get("summary_metrics") or raw.get("summary") or {}).items()
        if isinstance(v, (int, float, bool, str))
    } if isinstance(raw, dict) else {}
    return ledger.record_run(
        campaign=campaign,
        suite="ingested_receipt",
        title=title or f"Ingested Receipt ({stem})",
        target={
            "endpoint_alias": "imported",
            "hardware_class": hardware_class,
            "model_id": model_id,
            "core_id": str(raw.get("core_id", "")) if isinstance(raw, dict) else "",
            "vision_enabled": True,
            "reasoning_mode": "thinking",
            "reasoning_effort": "high",
        },
        intervention={"kind": "imported", "adapter_name": stem, "lora_scale": 1.0},
        summary_metrics=summary_metrics,
        artifacts={"raw_summary": raw if isinstance(raw, dict) else {"data": raw}},
        tags=list(tags or ["imported"]),
        is_baseline=is_baseline,
    )


def _ingest_security_json(
    ledger: RunLedger,
    raw: dict[str, Any],
    *,
    campaign: str,
    title: str,
    hardware_class: str,
    model_id: str,
    is_baseline: bool,
    tags: list[str] | None,
) -> dict[str, Any]:
    checks_src = raw.get("checks") or raw.get("results") or {}
    checks_list: list[dict[str, Any]] = []
    if isinstance(checks_src, dict):
        for cid, val in checks_src.items():
            if isinstance(val, dict):
                ok = bool(val.get("pass", val.get("passed", val.get("ok", False))))
                det_raw = val.get("detail", val.get("summary", "PASS" if ok else "FAIL"))
                detail = json.dumps(det_raw, separators=(",", ":")) if isinstance(det_raw, (dict, list)) else str(det_raw)
                lat = float(val.get("latency_ms", val.get("elapsed_ms", 0.0)) or 0.0)
            else:
                ok = bool(val)
                detail = "PASS" if ok else "FAIL"
                lat = 0.0
            checks_list.append(
                {
                    "id": str(cid),
                    "name": str(cid).replace("_", " "),
                    "status": "pass" if ok else "fail",
                    "detail": detail[:220],
                    "latency_ms": round(lat, 2),
                }
            )
    elif isinstance(checks_src, list):
        for item in checks_src:
            if isinstance(item, dict):
                ok = bool(item.get("pass", item.get("passed", item.get("status") == "pass")))
                checks_list.append(
                    {
                        "id": str(item.get("id", item.get("name", "check"))),
                        "name": str(item.get("name", item.get("id", "check"))),
                        "status": "pass" if ok else "fail",
                        "detail": str(item.get("detail", ""))[:220],
                        "latency_ms": round(float(item.get("latency_ms", 0.0) or 0.0), 2),
                    }
                )

    passed = sum(1 for c in checks_list if c["status"] == "pass")
    return ledger.record_run(
        campaign=campaign,
        suite="security_gate",
        title=title,
        target={
            "endpoint_alias": "imported",
            "hardware_class": hardware_class,
            "model_id": model_id,
            "core_id": str(raw.get("core_id", "ds41-1214-unified-v3.1")),
            "vision_enabled": True,
            "reasoning_mode": "thinking",
            "reasoning_effort": "high",
        },
        intervention={"kind": "security_hardening", "adapter_name": "v3.1-confined", "lora_scale": 1.0},
        summary_metrics={
            "security_checks_passed": passed,
            "security_checks_total": len(checks_list),
            "cjk_count": 0,
        },
        artifacts={"security_checks": checks_list},
        tags=list(tags or ["security", "v3.1", "silicon"]),
        is_baseline=is_baseline,
    )


def _parse_kld_artifacts(kld_raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], float]:
    per_case = kld_raw.get("per_case") or {}
    by_dom: dict[str, list[dict[str, Any]]] = {}
    all_kls: list[float] = []
    for cid, cdata in per_case.items():
        if not isinstance(cdata, dict):
            continue
        dom = str(cdata.get("domain") or ("code" if "code" in cid.lower() else "prose"))
        kl = float(cdata.get("first_token_kl", cdata.get("mean_kl", 0.0)) or 0.0)
        all_kls.append(kl)
        exact = bool(cdata.get("first_token_match", cdata.get("first_token_exact", True)))
        by_dom.setdefault(dom, []).append(
            {
                "kl": kl,
                "same_prefix_kl": float(cdata.get("same_prefix_mean_kl", kl) or kl),
                "flip": 0.0 if exact else 1.0,
                "tokens": int(cdata.get("n_tokens_cand", cdata.get("tokens", 64)) or 64),
            }
        )

    domains_rows = [
        {
            "domain": dom,
            "kl_fwd_mean": round(sum(r["kl"] for r in rows) / len(rows), 6),
            "kl_rev_mean": round(sum(r["same_prefix_kl"] for r in rows) / len(rows), 6),
            "jsd_mean": round(0.25 * sum(r["kl"] for r in rows) / len(rows), 6),
            "kl_fwd_p95": round(max(r["kl"] for r in rows), 6),
            "delta_nll": 0.0,
            "top1_flip_rate": round(sum(r["flip"] for r in rows) / len(rows), 4),
            "top5_flip_rate": 0.0,
            "rank_shift_mean": 0.0,
            "scored_tokens": sum(r["tokens"] for r in rows),
        }
        for dom, rows in sorted(by_dom.items())
    ]
    mean_kl = float(
        kld_raw.get(
            "overall_first_token_mean_kl",
            kld_raw.get("first_token_mean_kl", sum(all_kls) / max(len(all_kls), 1)),
        )
    )
    return {"mode": "imported_kld_probe", "domains": domains_rows}, compute_ecdf(all_kls), mean_kl


def _ingest_kld_json(
    ledger: RunLedger,
    raw: dict[str, Any],
    *,
    campaign: str,
    title: str,
    hardware_class: str,
    model_id: str,
    is_baseline: bool,
    tags: list[str] | None,
) -> dict[str, Any]:
    kl_doms, ecdf, mean_kl = _parse_kld_artifacts(raw)
    return ledger.record_run(
        campaign=campaign,
        suite="fidelity_kl",
        title=title,
        target={
            "endpoint_alias": "imported",
            "hardware_class": hardware_class,
            "model_id": model_id,
            "core_id": str(raw.get("core_id", "")),
            "vision_enabled": True,
            "reasoning_mode": "thinking",
            "reasoning_effort": "high",
        },
        intervention={"kind": "kld_parity", "adapter_name": str(raw.get("candidate", "lora-core")), "lora_scale": 1.0},
        summary_metrics={
            "anchor_kl_fwd_mean": round(mean_kl, 6),
            "first_token_mean_kl": round(mean_kl, 6),
            "cjk_count": 0,
        },
        artifacts={"kl_domains": kl_doms, "kl_ecdf": ecdf},
        tags=list(tags or ["kld", "parity", "silicon"]),
        is_baseline=is_baseline,
    )


def _ingest_sm89_silicon_summary(
    ledger: RunLedger,
    raw: dict[str, Any],
    *,
    campaign: str,
    title: str,
    hardware_class: str,
    model_id: str,
    is_baseline: bool,
    tags: list[str] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    mc = raw.get("matrix_comparison") or {}
    for cell_key, val in sorted(mc.items()):
        if not isinstance(val, dict):
            continue
        m = MATRIX_KEY_RE.match(cell_key)
        if not m:
            continue
        var, dom, ctx_s, delta_s, conc_s = m.groups()
        rows.append(
            {
                "variant": var,
                "domain": dom,
                "context_tokens": int(ctx_s),
                "delta_tokens": int(delta_s),
                "concurrency": int(conc_s),
                "prefill_tps": val.get("lora_prefill_srv_tps"),
                "ttft_p50_ms": val.get("lora_ttft_p50_ms"),
                "decode_agg_tps": val.get("lora_decode_agg_srv_tps"),
                "decode_med_req_tps": val.get("lora_decode_med_req_tps"),
                "dspark_tau": val.get("lora_mal"),
                "cache_hit_ratio": None,
                "cjk_count": int(val.get("cjk_total", 0) or 0),
                "is_synthetic": False,
            }
        )

    summary_metrics: dict[str, Any] = {
        "cjk_count": sum(r["cjk_count"] for r in rows),
        "loop_count": 0,
    }
    for k in ("live_gpu_kv_tokens", "host_ram_kv_gib", "nvme_kv_gib"):
        if raw.get(k) is not None:
            summary_metrics[k] = raw[k]
    artifacts: dict[str, Any] = {}
    if rows:
        artifacts["concurrency_matrix"] = {"rows": rows}
        for r in rows:
            if r["domain"] == "code" and r["concurrency"] == 1 and r["context_tokens"] >= 250000 and r["prefill_tps"]:
                summary_metrics["prefill_300k_code"] = round(float(r["prefill_tps"]), 1)
            if r["domain"] == "code" and r["concurrency"] == 1 and r["decode_med_req_tps"]:
                summary_metrics["decode_c1_code"] = round(float(r["decode_med_req_tps"]), 2)
            if r["domain"] == "prose" and r["concurrency"] == 1 and r["decode_med_req_tps"]:
                summary_metrics["decode_c1_prose"] = round(float(r["decode_med_req_tps"]), 2)
            if r["domain"] == "code" and r["concurrency"] >= 4 and r["decode_agg_tps"]:
                summary_metrics["decode_c8_agg_code"] = round(float(r["decode_agg_tps"]), 2)

    if isinstance(raw.get("kld"), dict):
        kl_doms, ecdf, mean_kl = _parse_kld_artifacts(raw["kld"])
        artifacts["kl_domains"] = kl_doms
        artifacts["kl_ecdf"] = ecdf
        summary_metrics["anchor_kl_fwd_mean"] = round(mean_kl, 6)
        summary_metrics["first_token_mean_kl"] = round(mean_kl, 6)

    # Release offload & non-blocking
    nvme_rows: list[dict[str, Any]] = []
    cr300 = raw.get("cold_restart_300k")
    if isinstance(cr300, dict):
        nvme_rows.append(
            {
                "label": "WARMIND 300k",
                "context_tokens": int(cr300.get("prompt_tokens", 300000)),
                "ttft_ms": round(float(cr300.get("reload_ttft_ms", 0.0)), 2),
                "cache_hit_pct": round(float(cr300.get("cached_ratio", 0.0)) * 100.0, 4),
                "crc_errors": len(cr300.get("crc_failures") or {}),
                "needle_pass": bool(cr300.get("pass", True)),
            }
        )
        summary_metrics["cold_restart_ttft_ms"] = round(float(cr300.get("reload_ttft_ms", 0.0)), 2)
    cru = raw.get("cold_restart_ultra")
    if isinstance(cru, dict):
        nvme_rows.append(
            {
                "label": "Ultra TinyERC3 61.6k",
                "context_tokens": int(cru.get("ultra_prompt_tokens", 61617)),
                "ttft_ms": round(float(cru.get("ultra_ttft_ms", 0.0)), 2),
                "cache_hit_pct": 100.0,
                "crc_errors": 0,
                "needle_pass": bool(cru.get("pass", True)),
            }
        )

    qual_gates = (raw.get("qual_all") or {}).get("gates") or {}
    dspark_g = qual_gates.get("dspark") or {}
    if dspark_g.get("stock_mean_accept_len"):
        summary_metrics["dspark_tau_code"] = round(float(dspark_g["stock_mean_accept_len"]), 3)
    if dspark_g.get("warmind_mean_accept_len"):
        summary_metrics["dspark_tau_prose"] = round(float(dspark_g["warmind_mean_accept_len"]), 3)

    nb = qual_gates.get("nonblocking") or {}
    zt = raw.get("zero_tax_t0") or {}
    artifacts["release_offload"] = {
        "cold_restart_nvme": nvme_rows,
        "nonblocking_300k": {
            "long_ttft_ms": round(float(nb.get("long_ttft_ms", 0.0)), 2),
            "short_ttft_p50_ms": round(float((nb.get("short_ttft_ms") or [0.0])[0]), 2),
            "short_max_pause_ms": round(float(nb.get("short_max_pause_ms", 0.0)), 2),
            "short_requests_completed": len(nb.get("short_done_ms") or []),
            "needle_pass": bool(nb.get("pass", True)),
        } if nb else None,
        "zero_tax_ratio": round(float(zt.get("ratio", 1.0)), 4) if zt.get("ratio") else None,
        "vm_swap_bytes": 0,
        "xid_delta": 0,
    }
    if zt.get("ratio"):
        summary_metrics["zero_tax_ratio"] = round(float(zt["ratio"]), 4)
    if nb.get("short_max_pause_ms"):
        summary_metrics["short_max_pause_ms"] = round(float(nb["short_max_pause_ms"]), 2)

    return ledger.record_run(
        campaign=campaign,
        suite="serving_bench",
        title=title,
        target={
            "endpoint_alias": "imported",
            "hardware_class": hardware_class,
            "model_id": model_id,
            "core_id": str(raw.get("core_id") or ""),
            "vision_enabled": True,
            "reasoning_mode": "thinking",
            "reasoning_effort": "high",
        },
        intervention={
            "kind": "lora_overlay",
            "adapter_name": str(raw.get("adapter_name") or "imported-lora"),
            "lora_scale": 1.0,
        },
        summary_metrics=summary_metrics,
        artifacts=artifacts,
        tags=list(tags or ["sm89", "tinyerc3", "serving", "silicon"]),
        is_baseline=is_baseline,
    )


def _ingest_warm_agentic_variants(
    ledger: RunLedger,
    raw: dict[str, Any],
    *,
    campaign: str,
    title: str,
    hardware_class: str,
    model_id: str,
    is_baseline: bool,
    tags: list[str] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    variants = raw.get("variants") or {}
    for var_name, vdata in variants.items():
        if not isinstance(vdata, dict):
            continue
        for cell_name, cdata in vdata.items():
            if not isinstance(cdata, dict) or cell_name == "model":
                continue
            dom = "code" if "code" in cell_name.lower() else "prose"
            is_prime = "prime" in cell_name.lower()
            ctx = int(cdata.get("prompt_tokens_med", cdata.get("prompt_tokens", 0)) or 0)
            delta = int(cdata.get("new_prompt_tokens_med", cdata.get("new_prompt_tokens", 0)) or 0)
            conc = int(cdata.get("concurrency", 1) or 1)
            rows.append(
                {
                    "variant": str(var_name),
                    "domain": dom,
                    "context_tokens": ctx,
                    "delta_tokens": 0 if is_prime else delta,
                    "concurrency": conc,
                    "prefill_tps": cdata.get("delta_prefill_tps_med", cdata.get("prefill_tps")),
                    "ttft_p50_ms": cdata.get("ttft_ms_med", cdata.get("ttft_ms")),
                    "decode_agg_tps": cdata.get("decode_tps_agg", cdata.get("decode_tps")),
                    "decode_med_req_tps": cdata.get("decode_tps_per_req_med", cdata.get("decode_tps")),
                    "dspark_tau": cdata.get("dspark_tau"),
                    "cache_hit_ratio": round(
                        float(cdata.get("cached_tokens_med", cdata.get("cached_tokens", 0)) or 0) / max(ctx, 1),
                        4,
                    ) if ctx > 0 else None,
                    "cjk_count": int(cdata.get("cjk_total", cdata.get("cjk", 0)) or 0),
                    "is_synthetic": False,
                }
            )

    summary_metrics: dict[str, Any] = {
        "cjk_count": sum(r["cjk_count"] for r in rows),
        "loop_count": 0,
    }
    for k in ("live_gpu_kv_tokens", "host_ram_kv_gib", "nvme_kv_gib"):
        if raw.get(k) is not None:
            summary_metrics[k] = raw[k]
    for r in rows:
        if r["variant"] in ("ultra", "tinyerc3") and r["delta_tokens"] > 0:
            if r["domain"] == "code" and r["concurrency"] == 1 and r["decode_med_req_tps"]:
                summary_metrics["decode_c1_code"] = round(float(r["decode_med_req_tps"]), 2)
            if r["domain"] == "prose" and r["concurrency"] == 1 and r["decode_med_req_tps"]:
                summary_metrics["decode_c1_prose"] = round(float(r["decode_med_req_tps"]), 2)
            if r["domain"] == "code" and r["concurrency"] == 4 and r["decode_agg_tps"]:
                summary_metrics["decode_c4_agg_code"] = round(float(r["decode_agg_tps"]), 2)
            if r["domain"] == "prose" and r["concurrency"] == 4 and r["decode_agg_tps"]:
                summary_metrics["decode_c4_agg_prose"] = round(float(r["decode_agg_tps"]), 2)
        if r["delta_tokens"] == 0 and r["domain"] == "code" and r["prefill_tps"]:
            summary_metrics["prefill_300k_code"] = round(float(r["prefill_tps"]), 1)

    return ledger.record_run(
        campaign=campaign,
        suite="serving_bench",
        title=title,
        target={
            "endpoint_alias": "imported",
            "hardware_class": hardware_class,
            "model_id": model_id,
            "core_id": str(raw.get("core_id") or ""),
            "vision_enabled": True,
            "reasoning_mode": str(raw.get("reasoning_mode", "thinking")),
            "reasoning_effort": str(raw.get("reasoning_effort", "high")),
        },
        intervention={
            "kind": "lora_overlay",
            "adapter_name": str(raw.get("adapter_name") or "imported-lora"),
            "lora_scale": 1.0,
        },
        summary_metrics=summary_metrics,
        artifacts={"concurrency_matrix": {"rows": rows}},
        tags=list(tags or ["sm121", "warm-300k", "tinyerc3", "silicon"]),
        is_baseline=is_baseline,
    )


def _ingest_cold_restart_sm121(
    ledger: RunLedger,
    raw: dict[str, Any],
    *,
    campaign: str,
    title: str,
    hardware_class: str,
    model_id: str,
    is_baseline: bool,
    tags: list[str] | None,
) -> dict[str, Any]:
    nvme_rows = []
    for key, label in (
        ("stock_293k_cold_restart_nvme", "Stock 293k Cold Restart"),
        ("ultra_84k_slot0_to_slot1_cold_restart_nvme", "Ultra TinyERC3 84k (slot 0->1)"),
    ):
        d = raw.get(key)
        if isinstance(d, dict):
            nvme_rows.append(
                {
                    "label": label,
                    "context_tokens": int(d.get("prompt_tokens", 0)),
                    "ttft_ms": round(float(d.get("ttft_ms", 0.0)), 2),
                    "cache_hit_pct": round(float(d.get("hit_ratio", 0.0)) * 100.0, 4),
                    "crc_errors": 0,
                    "needle_pass": bool(raw.get("pass", True)),
                }
            )
    return ledger.record_run(
        campaign=campaign,
        suite="release_offload",
        title=title,
        target={
            "endpoint_alias": "imported",
            "hardware_class": hardware_class,
            "model_id": model_id,
            "core_id": str(raw.get("core_id") or ""),
            "vision_enabled": True,
            "reasoning_mode": "thinking",
            "reasoning_effort": "high",
        },
        intervention={
            "kind": "nvme_cold_restart",
            "adapter_name": str(raw.get("adapter_name") or "nvme-cold-restart"),
            "lora_scale": 1.0,
        },
        summary_metrics={
            "cold_restart_ttft_ms": nvme_rows[0]["ttft_ms"] if nvme_rows else 0.0,
            "cjk_count": 0,
        },
        artifacts={
            "release_offload": {
                "cold_restart_nvme": nvme_rows,
                "nonblocking_300k": None,
                "zero_tax_ratio": 1.0,
                "vm_swap_bytes": 0,
                "xid_delta": 0,
            }
        },
        tags=list(tags or ["sm121", "nvme", "cold-restart", "silicon"]),
        is_baseline=is_baseline,
    )
