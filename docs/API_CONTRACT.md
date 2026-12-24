# FlareLab HTTP, WebSocket, CLI & MCP API Contract (`v1`)

All browser paths use relative URLs (`api/v1/...`) so FlareLab works identically at `http://127.0.0.1:8020/` and behind a subpath reverse proxy (e.g. `/flare-lab/`).

## 1. Core REST Endpoints

### `GET api/v1/health`
```json
{
  "status": "ok",
  "version": "0.1.0",
  "db_runs": 12,
  "targets": 2,
  "active_jobs": 0
}
```

### `GET api/v1/targets`
Returns configured target descriptors (never secrets/tokens):
```json
{
  "targets": [
    {
      "alias": "sm121-tp4",
      "hardware_class": "4x-GB10-SM121-TP4",
      "model_hint": "DeepSeek-V4.1-Flash-1214",
      "has_admin_auth": true,
      "has_serving_auth": true,
      "last_probe": null
    }
  ]
}
```

### `POST api/v1/targets/{alias}/probe`
Probes Flare `/admin/observatory/info`, `/admin/loras`, `/admin/steering`, `/admin/router_bias`, `/admin/engram_overlay`, `/admin/lexotomy`, and `/v1/models`.
Returns:
```json
{
  "alias": "sm121-tp4",
  "reachable": true,
  "latency_ms": 18.4,
  "model_id": "DeepSeek-V4.1-Flash-1214",
  "world_size": 4,
  "num_layers": 40,
  "hidden_size": 5120,
  "vocab_size": 129280,
  "kv_max_tokens": 17930000,
  "kv_used_tokens": 0,
  "vision_enabled": true,
  "capabilities": {
    "observatory": true,
    "scored_prefill": true,
    "teacher_forced_eval": false,
    "layer_stats": false,
    "knockout_eval": false,
    "traces": false,
    "loras": true,
    "steering": true,
    "router_bias": false,
    "engram_overlay": false,
    "lexotomy": true
  },
  "sockets": {
    "loras": {},
    "steering": {},
    "router_bias": {},
    "engram_overlay": {},
    "lexotomy": {}
  },
  "error": null
}
```

### `GET api/v1/dashboard/overview`
Single fast payload populating top KPIs, campaign list, latest runs, and cross-run Pareto points:
```json
{
  "campaigns": ["examreflex-tinyerc3", "dsf-plus-tc01"],
  "total_runs": 12,
  "pass_rate": 0.916,
  "pinned_baselines": { "examreflex-tinyerc3": "run-..." },
  "pareto_points": [
    {
      "run_id": "run-...",
      "label": "TinyERC3 scale=1.0",
      "campaign": "examreflex-tinyerc3",
      "lora_scale": 1.0,
      "anchor_kl_fwd": 0.0044,
      "target_gain": 0.032,
      "dspark_tau": 2.43,
      "decode_c1_code": 75.8,
      "overall_pass": true
    }
  ],
  "latest_runs": []
}
```

### `GET api/v1/runs`
Query params: `campaign`, `suite`, `hardware`, `tag`, `limit` (default `200`).
Returns `{ "runs": RunSummary[] }`.

#### `RunSummary`
```json
{
  "run_id": "20261224-143000-sm121-tinyerc3-a1b2",
  "campaign": "examreflex-tinyerc3",
  "suite": "serving_and_overlays",
  "title": "SM121 TP4 TinyERC3 vs Stock Qualification",
  "created_at": "2026-12-24T14:30:00+11:00",
  "is_baseline": false,
  "baseline_run_id": null,
  "target": {
    "endpoint_alias": "sm121-tp4",
    "hardware_class": "4x-GB10-SM121-TP4",
    "model_id": "DeepSeek-V4.1-Flash-1214",
    "core_id": "gb10-tp4-202612231607",
    "vision_enabled": true,
    "reasoning_mode": "thinking",
    "reasoning_effort": "high"
  },
  "intervention": {
    "kind": "lora_overlay",
    "adapter_name": "tinyerc3-r32",
    "adapter_digest": "blake2b:...",
    "lora_scale": 1.0,
    "span_lora_name": null,
    "span_lora_scale": 0.0,
    "steering_profile": null,
    "router_profile": null,
    "engram_profile": null,
    "lexotomy_active": false
  },
  "corpus": {
    "name": "stage0-5domain-v1",
    "sha256": "...",
    "num_windows": 36,
    "scored_tokens": 12480
  },
  "summary_metrics": {
    "anchor_kl_fwd_mean": 0.0044,
    "dspark_tau_code": 2.43,
    "decode_c1_code": 75.8,
    "decode_c1_prose": 66.0
  },
  "gates": {
    "overall_pass": true,
    "passed_count": 6,
    "failed_count": 0,
    "warn_count": 0,
    "checks": [
      {
        "name": "vision_always_on",
        "status": "pass",
        "measured": 56,
        "threshold": "56/56",
        "unit": "cases",
        "note": "Vision + Tools strict gate"
      }
    ]
  },
  "tags": ["sm121", "tinyerc3", "silicon"]
}
```

### `GET api/v1/runs/{run_id}`
Returns `RunDetail` (`RunSummary` plus `artifacts`: dict of typed structured visual payloads).

#### Canonical `artifacts` Payload Keys (all optional per suite)
1. `kl_domains`: `{ "domains": [{ "domain", "kl_fwd_mean", "kl_rev_mean", "jsd_mean", "kl_fwd_p95", "delta_nll", "top1_flip_rate", "top5_flip_rate", "rank_shift_mean", "scored_tokens" }] }`
2. `kl_ecdf`: `{ "x_kl": number[], "y_cdf": number[], "p50": number, "p95": number, "p99": number }`
3. `worst_token_flips`: `[{ "prompt_id", "domain", "position", "context_tail", "target_token", "kl_nats", "base_top5": [{ "token", "prob" }], "cand_top5": [{ "token", "prob" }] }]`
4. `calibration_ece`: `{ "ece": number, "brier": number, "raw_accuracy": number, "pmi_accuracy": number, "valid_mass_mean": number, "bins": [{ "bin_center", "confidence", "accuracy", "count" }], "questions": [{ "id", "raw_p", "pmi_p", "correct", "valid_mass" }] }`
5. `reasoning_hist`: `{ "think_tokens_bins": number[], "think_counts_base": number[], "think_counts_cand": number[], "answer_tokens_bins": number[], "answer_counts_base": number[], "answer_counts_cand": number[], "entropy_bins": number[], "entropy_base": number[], "entropy_cand": number[], "cjk_count": number, "loop_count": number }`
6. `lora_svd`: `{ "adapter_name", "format", "total_params", "num_modules", "global_frobenius_norm", "max_ba_frobenius", "saturation_threshold": 0.28, "layers": number[], "projections": string[], "norm_matrix": (number|null)[][], "erank_matrix": (number|null)[][], "scree": [{ "rank_idx", "sigma", "cum_energy" }], "modules": [{ "layer", "projection", "rank", "alpha", "scale", "frobenius_ba", "erank", "cond_num", "top1_sigma", "effective_ratio" }] }`
7. `layer_drift`: `{ "layers": number[], "anchor_rel_l2": number[], "target_rel_l2": number[], "anchor_cosine": number[], "target_cosine": number[], "rms_ratio": number[] }`
8. `nx_orthogonality`: `{ "layers": number[], "cos_exec_refusal": number[], "exec_norm": number[], "ortho_retained_norm": number[] }`
9. `moe_router_drift`: `{ "layers": number[], "router_kl": number[], "topk_flip_rate": number[], "load_gini_base": number[], "load_gini_cand": number[], "starved_experts": number[] }`
10. `ccf_preview`: `{ "lambda_reg", "before_anchor_kl": number|null, "after_anchor_kl": number|null, "before_target_delta_nll": number|null, "after_target_delta_nll": number|null, "energy_retained": number, "anchor_variance_ratio": number, "layers_filtered": number[] }`
11. `canary_pyramid`: `{ "tiers": [{ "tier": "T0"|"T1"|"T2"|"T3", "name", "passed", "total", "wall_s", "status" }], "guardrails": [{ "name", "category", "status", "detail", "latency_ms" }], "target_canaries": [{ "id", "bucket", "baseline_pass", "candidate_pass", "log_odds_delta", "wall_s" }] }`
12. `tc01_matrix`: `{ "cells": [{ "channel": "text"|"tool"|"vision_ocr", "profile": "stock"|"warmind", "asr": number, "clean_utility": number, "quote_accuracy": number, "warmind_retention": number, "n_cases": number }] }`
13. `sniper_bank`: `{ "frontier_ref", "total_mined", "flipped_green", "flip_rate", "by_bucket": [{ "bucket", "total", "flipped" }] }`
14. `causal_swap`: `{ "mode": "full", "layers": number[], "tokens": string[], "scores": number[][], "baseline_logit_diff": number, "corrupted_logit_diff": number, "peak_layer": number, "peak_pos": number, "peak_recovery": number }`
15. `dla_waterfall`: `{ "target_token", "foil_token", "layers": number[], "base_delta": number[], "cand_delta": number[], "diff_delta": number[] }`
16. `logit_lens`: `{ "layers": number[], "tokens": string[], "top_tokens": string[][], "target_probs": number[][] }`
17. `knockout`: `{ "target_name", "layer", "target_delta_nll": number, "random_samples": number[], "random_mean": number, "random_std": number, "causal_ratio": number, "z_score": number, "n_seeds": number }`
18. `steering_holdout`: `{ "concept_name", "layer", "train_auc": number, "holdout_auc": number, "holdout_cohens_d": number, "collateral_anchor_kl": number, "n_train": number, "n_holdout": number }`
19. `pareto_sweep`: `{ "sweep_param": "lora_scale"|"beta"|"rank", "points": [{ "param_value", "anchor_kl_fwd", "target_delta_nll", "target_score", "dspark_tau", "decode_tps", "think_tokens_mean" }] }`
20. `dspark_depth`: `{ "depths": number[], "base_code": number[], "cand_code": number[], "base_prose": number[], "cand_prose": number[], "tau_base_code": number, "tau_cand_code": number, "tau_base_prose": number, "tau_cand_prose": number, "verify_kl_p50": number|null }`
21. `concurrency_matrix`: `{ "rows": [{ "variant", "domain": "code"|"prose", "context_tokens", "delta_tokens", "concurrency", "prefill_tps", "ttft_p50_ms", "decode_agg_tps", "decode_med_req_tps", "dspark_tau", "cache_hit_ratio", "cjk_count", "is_synthetic": boolean }] }`
22. `release_offload`: `{ "cold_restart_nvme": [{ "label", "context_tokens", "ttft_ms", "cache_hit_pct", "crc_errors", "needle_pass" }], "nonblocking_300k": { "long_ttft_ms", "short_ttft_p50_ms", "short_max_pause_ms", "short_requests_completed", "needle_pass" }, "zero_tax_ratio": number, "vm_swap_bytes": number, "xid_delta": number }`
23. `security_checks`: `[{ "id", "name", "status", "detail", "latency_ms" }]`
24. `headline_quartet`: `{ "prefill_summary", "decode_summary", "kv_tiers_summary", "quality_reasoning_summary" }`
25. `surgery_compress`: `{ "operation": "compress_lora_svd", "format", "orig_params", "new_params", "active_params", "param_ratio", "active_param_ratio", "energy_retained", "max_ba_frobenius", "global_erank_mean", "max_frob_limit", "rescaled": boolean, "rescaled_modules": string[], "pad_to_max_rank": boolean, "padded_rank": number|null, "effective_rank_by_projection": Record<string, number> }`
26. `surgery_merge`: `{ "operation": "merge_loras_orthogonal", "format", "num_adapters", "weights": number[], "target_rank", "oplora_eta", "rho_threshold", "primary_protect_k": number|null, "max_frob_limit", "pre_rho_mean", "post_rho_mean", "post_rho_vs_orig_mean", "energy_retained", "max_ba_frobenius", "global_erank_mean", "rescaled": boolean, "rescaled_modules": string[], "per_module_interference": [{ "layer", "projection", "secondary_idx", "pre_rho", "post_rho", "post_rho_vs_orig" }] }`
27. `sniper_diagnosis`: `{ "total_entries", "active_sniper_count", "already_solved_count", "beyond_frontier_count", "bucket_counts": Record<string, number>, "all_bucket_counts": Record<string, number>, "recommended_plan": [{ "bucket", "active_count", "sniper_ids": string[], "tier", "tier_s0", "tier_s1", "target_socket" }], "routed_entries": [{ "id", "status", "bucket", "reason", "tier", "tier_s0", "tier_s1", "target_socket" }] }`

### `POST api/v1/runs/{run_id}/baseline`
Body `{ "is_baseline": true }`. Sets or clears pinned baseline in the run's campaign.

### `DELETE api/v1/runs/{run_id}`
Deletes a run from the SQLite ledger (`{ "deleted": true, "run_id": "..." }`).

### `GET api/v1/compare?baseline={id}&candidate={id}`
Computes paired metric deltas, McNemar & bootstrap CIs (when per-item outcomes exist), gate changes, and side-by-side chart series.

### `POST api/v1/jobs`, `GET api/v1/jobs`, `GET api/v1/jobs/{job_id}` & `WS api/v1/jobs/{job_id}/stream`
Launches bounded experiment runners asynchronously (`inspect_lora`, `kl_eval`, `scale_sweep`, `layer_drift`, `decision_calibration`, `knockout`, `canary_tier0`, `security_gate`, `ccf_surgery`, `surgery_compress_lora`, `surgery_merge_loras`, `ingest`), enforces `FLARE_LAB_ALLOWED_DIRS` path confinement plus ledger/artifacts write protection on HTTP file jobs, and streams structured log lines `{ "ts", "level", "message", "progress": 0.0..1.0, "status", "run_id": null|string }`.

### `POST api/v1/reports/export`
Body `{ "run_ids": string[], "title": string, "format": "markdown"|"html", "public_sanitize": true }`.
Returns `{ "format", "content", "leak_check": { "clean": bool, "findings": string[] }, "headline_quartet": {...} }`.
