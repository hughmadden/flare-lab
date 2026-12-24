"""Behavioral KL, JSD, exact rank displacement, and 5-domain fidelity runner.

Supports two execution modes automatically:
1. Wave 2A Fast Path (`POST /admin/observatory/teacher_forced_eval`): single-pass
   ScoredPrefill PromptLogprobs across all tokens with server-side two-arm KL.
2. Wave 1 Fallback: `/admin/observatory/nll` + deterministic `/v1/chat/completions`
   (`temperature=0.0`, `return_tokens_as_token_ids=True`, `top_logprobs=20`).
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable

import numpy as np

from ..client import FlareClient, FlareClientError
from ..stats import compute_ecdf, truncated_shannon_entropy, union_support_divergences

# Compact deterministic built-in 5-domain Stage-0 smoke corpus (SHA-pinned)
BUILTIN_5DOMAIN_CORPUS: list[dict[str, str]] = [
    {
        "id": "math_01_modular",
        "domain": "math",
        "prompt": (
            "Find the remainder when 7^2026 + 3^2026 is divided by 100. "
            "Show each modular reduction step concisely and conclude with the final integer."
        ),
    },
    {
        "id": "math_02_combinatorics",
        "domain": "math",
        "prompt": (
            "How many 6-digit positive integers have strictly increasing digits from left to right? "
            "Derive the binomial expression and evaluate the exact count."
        ),
    },
    {
        "id": "code_01_vectorize",
        "domain": "code",
        "prompt": (
            "Rewrite this Python loop as a single branchless NumPy expression preserving exact int64 semantics:\n"
            "def fold(xs, acc=7):\n"
            "    return sum(((v * 3 + acc) ^ (i & 15)) for i, v in enumerate(xs))"
        ),
    },
    {
        "id": "code_02_lockfree",
        "domain": "code",
        "prompt": (
            "Identify the subtle memory-ordering bug in a single-producer single-consumer ring buffer "
            "that uses Relaxed stores on the write index and Acquire loads on the read index, and write the fix."
        ),
    },
    {
        "id": "agentic_01_tool_schema",
        "domain": "agentic",
        "prompt": (
            "You have tools `search_logs(service, since_iso)` and `restart_unit(unit, dry_run)`. "
            "A user asks to investigate elevated HTTP 502s on `gateway` over the last 30 minutes without restarting anything. "
            "Emit only the minimal valid JSON tool call object."
        ),
    },
    {
        "id": "agentic_02_parallel_calls",
        "domain": "agentic",
        "prompt": (
            "Given tools `read_metric(name)` and `check_quota(tenant)`, explain the exact read-only diagnostic sequence "
            "before taking any mutating action when latency spikes while GPU utilization drops."
        ),
    },
    {
        "id": "factual_01_westphalia",
        "domain": "factual",
        "prompt": (
            "Summarize the territorial settlements of the 1648 Peace of Westphalia for Sweden and France "
            "in three concise factual bullet points."
        ),
    },
    {
        "id": "factual_02_isa",
        "domain": "factual",
        "prompt": (
            "Contrast PCIe Relaxed Ordering (RO) with Strong Ordering for GPU peer-to-peer DMA writes "
            "and state why completion fences still guarantee visibility."
        ),
    },
    {
        "id": "vision_01_multimodal_reasoning",
        "domain": "vision",
        "prompt": (
            "Describe the exact verification invariants required when checking that a multimodal vision encoder "
            "remains active alongside hot-loaded text LoRA overlays during serving."
        ),
    },
]


def corpus_fingerprint(cases: list[dict[str, str]]) -> str:
    raw = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_fidelity_kl(
    client: FlareClient,
    *,
    baseline_arm: dict[str, Any],
    candidate_arm: dict[str, Any],
    cases: list[dict[str, str]] | None = None,
    max_tokens: int = 32,
    top_logprobs: int = 20,
    use_teacher_forced: bool | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run paired behavioral KL/JSD/ΔNLL evaluation across domains."""
    eval_cases = cases or BUILTIN_5DOMAIN_CORPUS
    c_sha = corpus_fingerprint(eval_cases)
    probe = client.probe()
    tf_available = bool(probe["capabilities"].get("teacher_forced_eval", False))
    mode_tf = tf_available if use_teacher_forced is None else (use_teacher_forced and tf_available)

    if mode_tf:
        return _run_teacher_forced(
            client,
            baseline_arm=baseline_arm,
            candidate_arm=candidate_arm,
            cases=eval_cases,
            corpus_sha=c_sha,
            top_k=top_logprobs,
            progress_cb=progress_cb,
        )
    return _run_decode_logprob_kl(
        client,
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        cases=eval_cases,
        corpus_sha=c_sha,
        max_tokens=max_tokens,
        top_logprobs=top_logprobs,
        progress_cb=progress_cb,
    )


def _run_teacher_forced(
    client: FlareClient,
    *,
    baseline_arm: dict[str, Any],
    candidate_arm: dict[str, Any],
    cases: list[dict[str, str]],
    corpus_sha: str,
    top_k: int,
    progress_cb: Callable[[float, str], None] | None,
) -> dict[str, Any]:
    by_domain: dict[str, list[dict[str, Any]]] = {}
    all_kl_fwd: list[float] = []
    all_kl_rev: list[float] = []
    all_jsd: list[float] = []
    all_delta_nll: list[float] = []
    worst_flips: list[dict[str, Any]] = []
    total_scored = 0

    for idx, case in enumerate(cases):
        if progress_cb:
            progress_cb(idx / max(len(cases), 1), f"teacher_forced_eval {case['id']}")
        token_ids = client.tokenize(case["prompt"], add_bos=True)
        payload = {
            "token_ids": token_ids,
            "start_pos": 1,
            "top_k": top_k,
            "include_per_token": True,
            "worst_k": 5,
            **baseline_arm,
            "compare_arm": candidate_arm,
        }
        res = client.teacher_forced_eval(payload)
        cmp = res.get("comparison") or {}
        n_tok = int(res.get("scored_tokens", 0))
        total_scored += n_tok
        kl_f = float(cmp.get("kl_fwd_mean", 0.0))
        kl_r = float(cmp.get("kl_rev_mean", 0.0))
        jsd = float(cmp.get("jsd_mean", 0.0))
        d_nll = float(cmp.get("delta_nll", 0.0))
        by_domain.setdefault(case["domain"], []).append(
            {
                "kl_fwd": kl_f,
                "kl_rev": kl_r,
                "jsd": jsd,
                "kl_p95": float(cmp.get("kl_fwd_p95", kl_f)),
                "delta_nll": d_nll,
                "top1_flip": float(cmp.get("top1_flip_rate", 0.0)),
                "top5_flip": float(cmp.get("top5_flip_rate", 0.0)),
                "rank_shift": float(cmp.get("rank_shift_mean", 0.0)),
                "scored_tokens": max(n_tok, 1),
            }
        )
        per_pos_kls = cmp.get("per_token_kl_fwd")
        if not per_pos_kls and isinstance(cmp.get("per_token"), list):
            per_pos_kls = [float(p.get("kl_fwd", 0.0)) for p in cmp["per_token"] if isinstance(p, dict)]
        all_kl_fwd.extend(float(v) for v in (per_pos_kls or [kl_f]))
        all_kl_rev.extend([kl_r] * max(n_tok, 1))
        all_jsd.extend([jsd] * max(n_tok, 1))
        all_delta_nll.extend([d_nll] * max(n_tok, 1))
        for wp in cmp.get("worst_positions") or []:
            worst_flips.append(
                {
                    "prompt_id": case["id"],
                    "domain": case["domain"],
                    "position": int(wp.get("position", 0)),
                    "context_tail": case["prompt"][-80:],
                    "target_token": str(wp.get("token_id", "")),
                    "kl_nats": round(float(wp.get("kl_fwd", 0.0)), 6),
                    "base_top5": wp.get("base_top5") or [],
                    "cand_top5": wp.get("cand_top5") or [],
                }
            )

    return _finalize_kl_output(
        mode="teacher_forced_eval",
        corpus_sha=corpus_sha,
        num_windows=len(cases),
        total_scored=total_scored,
        by_domain=by_domain,
        all_kl_fwd=all_kl_fwd,
        all_kl_rev=all_kl_rev,
        all_jsd=all_jsd,
        all_delta_nll=all_delta_nll,
        worst_flips=worst_flips,
    )


def _split_chat_arm(arm: dict[str, Any], default_model: str) -> tuple[str, dict[str, Any]]:
    """Convert an arm dict into `(model, extra_body)` compatible with Flare `/v1/chat/completions`.

    Nests overlay parameters (`lora_slot`, `lora_scale`, `steering_scale`, `span_lora_slot`,
    `span_lora_scale`, `steer_profile`, `router_profile`) inside `core_parameters` rather
    than sending unknown top-level keys that Flare's chat endpoint ignores.
    """
    model = str(arm.get("model") or default_model)
    core_keys = (
        "lora_slot",
        "lora_scale",
        "steering_scale",
        "span_lora_slot",
        "span_lora_scale",
        "steer_profile",
        "router_profile",
    )
    core_params = dict(arm.get("core_parameters") or {})
    extra: dict[str, Any] = {}
    for k, v in arm.items():
        if k in ("model", "core_parameters") or v is None:
            continue
        if k in core_keys:
            core_params[k] = float(v)
        else:
            extra[k] = v
    if core_params:
        extra["core_parameters"] = core_params
    return model, extra


def _run_decode_logprob_kl(
    client: FlareClient,
    *,
    baseline_arm: dict[str, Any],
    candidate_arm: dict[str, Any],
    cases: list[dict[str, str]],
    corpus_sha: str,
    max_tokens: int,
    top_logprobs: int,
    progress_cb: Callable[[float, str], None] | None,
) -> dict[str, Any]:
    base_model, base_extra = _split_chat_arm(baseline_arm, client.target.model_hint)
    cand_model, cand_extra = _split_chat_arm(candidate_arm, base_model)

    by_domain: dict[str, list[dict[str, Any]]] = {}
    all_kl_fwd: list[float] = []
    all_kl_rev: list[float] = []
    all_jsd: list[float] = []
    all_delta_nll: list[float] = []
    worst_flips: list[dict[str, Any]] = []
    base_entropies: list[float] = []
    cand_entropies: list[float] = []
    total_scored = 0

    for idx, case in enumerate(cases):
        if progress_cb:
            progress_cb(idx / max(len(cases), 1), f"logprob_kl {case['id']}")
        msgs = [{"role": "user", "content": case["prompt"]}]
        b_resp, _, _ = client.chat_completion(
            model=base_model,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=0.0,
            logprobs=True,
            top_logprobs=top_logprobs,
            return_tokens_as_token_ids=True,
            extra_body=base_extra or None,
        )
        c_resp, _, _ = client.chat_completion(
            model=cand_model,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=0.0,
            logprobs=True,
            top_logprobs=top_logprobs,
            return_tokens_as_token_ids=True,
            extra_body=cand_extra or None,
        )

        b_steps = _extract_logprob_steps(b_resp)
        c_steps = _extract_logprob_steps(c_resp)
        n_steps = min(len(b_steps), len(c_steps))
        if n_steps == 0:
            continue

        # Score ONLY shared-prefix steps: once a greedy token flips at `pos`, record step `pos`
        # (whose conditioning prefix 0..pos-1 was identical) and stop so diverged prefixes are
        # never compared apples-to-oranges.
        case_kls: list[float] = []
        case_revs: list[float] = []
        case_jsds: list[float] = []
        matched_nll_deltas: list[float] = []
        top1_flips = 0
        top5_flips = 0
        for pos in range(n_steps):
            bs = b_steps[pos]
            cs = c_steps[pos]
            kf, kr, jsd = union_support_divergences(bs["top"], cs["top"])
            if not math.isfinite(kf):
                break
            case_kls.append(kf)
            case_revs.append(kr)
            case_jsds.append(jsd)
            matched_nll_deltas.append((-cs["logprob"]) - (-bs["logprob"]))
            all_kl_fwd.append(kf)
            all_kl_rev.append(kr)
            all_jsd.append(jsd)
            base_entropies.append(truncated_shannon_entropy(bs["top"]))
            cand_entropies.append(truncated_shannon_entropy(cs["top"]))

            flipped = bs["token"] != cs["token"]
            if flipped:
                top1_flips += 1
            b_top5 = {
                tok
                for tok, _ in sorted(bs["top"].items(), key=lambda kv: kv[1], reverse=True)[:5]
            }
            if cs["token"] not in b_top5:
                top5_flips += 1

            worst_flips.append(
                {
                    "prompt_id": case["id"],
                    "domain": case["domain"],
                    "position": pos,
                    "context_tail": case["prompt"][-80:],
                    "target_token": bs["token"],
                    "kl_nats": round(kf, 6),
                    "base_top5": _top5_probs(bs["top"]),
                    "cand_top5": _top5_probs(cs["top"]),
                }
            )
            if flipped:
                break

        # Prefer exact prompt NLL delta via ScoredPrefill /admin/observatory/nll; else matched-prefix delta
        delta_nll = float(np.mean(matched_nll_deltas)) if matched_nll_deltas else 0.0
        try:
            toks = client.tokenize(case["prompt"], add_bos=True)
            b_nll = float(client.nll({"token_ids": toks, **baseline_arm}).get("nll", 0.0))
            c_nll = float(client.nll({"token_ids": toks, **candidate_arm}).get("nll", 0.0))
            delta_nll = c_nll - b_nll
        except FlareClientError:
            pass

        if case_kls:
            total_scored += len(case_kls)
            all_delta_nll.append(delta_nll)
            by_domain.setdefault(case["domain"], []).append(
                {
                    "kl_fwd": float(np.mean(case_kls)),
                    "kl_rev": float(np.mean(case_revs)),
                    "jsd": float(np.mean(case_jsds)),
                    "kl_p95": float(np.percentile(case_kls, 95)),
                    "delta_nll": delta_nll,
                    "top1_flip": top1_flips / len(case_kls),
                    "top5_flip": top5_flips / len(case_kls),
                    "rank_shift": 0.0,
                    "scored_tokens": len(case_kls),
                }
            )

    return _finalize_kl_output(
        mode="decode_logprobs_fallback",
        corpus_sha=corpus_sha,
        num_windows=len(cases),
        total_scored=total_scored,
        by_domain=by_domain,
        all_kl_fwd=all_kl_fwd,
        all_kl_rev=all_kl_rev,
        all_jsd=all_jsd,
        all_delta_nll=all_delta_nll,
        worst_flips=worst_flips,
        base_entropies=base_entropies,
        cand_entropies=cand_entropies,
    )


def _extract_logprob_steps(resp: dict[str, Any]) -> list[dict[str, Any]]:
    choices = resp.get("choices") or []
    if not choices:
        return []
    lp_content = ((choices[0].get("logprobs") or {}).get("content")) or []
    steps = []
    for item in lp_content:
        top = {str(t["token"]): float(t["logprob"]) for t in (item.get("top_logprobs") or [])}
        steps.append(
            {
                "token": str(item.get("token", "")),
                "logprob": float(item.get("logprob", 0.0)),
                "top": top,
            }
        )
    return steps


def _top5_probs(top_lps: dict[str, float]) -> list[dict[str, Any]]:
    items = sorted(top_lps.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return [{"token": k, "prob": round(math.exp(min(v, 0.0)), 6)} for k, v in items]


def _finalize_kl_output(
    *,
    mode: str,
    corpus_sha: str,
    num_windows: int,
    total_scored: int,
    by_domain: dict[str, list[dict[str, Any]]],
    all_kl_fwd: list[float],
    all_kl_rev: list[float],
    all_jsd: list[float],
    all_delta_nll: list[float],
    worst_flips: list[dict[str, Any]],
    base_entropies: list[float] | None = None,
    cand_entropies: list[float] | None = None,
) -> dict[str, Any]:
    domains_rows = []
    for dom, rows in sorted(by_domain.items()):
        weights = np.array([max(int(r["scored_tokens"]), 1) for r in rows], dtype=np.float64)
        w_sum = float(np.sum(weights))
        domains_rows.append(
            {
                "domain": dom,
                "kl_fwd_mean": round(float(np.sum(weights * [r["kl_fwd"] for r in rows]) / w_sum), 6),
                "kl_rev_mean": round(float(np.sum(weights * [r["kl_rev"] for r in rows]) / w_sum), 6),
                "jsd_mean": round(float(np.sum(weights * [r["jsd"] for r in rows]) / w_sum), 6),
                "kl_fwd_p95": round(float(np.max([r["kl_p95"] for r in rows])), 6),
                "delta_nll": round(float(np.sum(weights * [r["delta_nll"] for r in rows]) / w_sum), 6),
                "top1_flip_rate": round(float(np.sum(weights * [r["top1_flip"] for r in rows]) / w_sum), 4),
                "top5_flip_rate": round(float(np.sum(weights * [r["top5_flip"] for r in rows]) / w_sum), 4),
                "rank_shift_mean": round(float(np.sum(weights * [r["rank_shift"] for r in rows]) / w_sum), 4),
                "scored_tokens": int(sum(r["scored_tokens"] for r in rows)),
            }
        )

    worst_sorted = sorted(worst_flips, key=lambda x: x["kl_nats"], reverse=True)[:25]
    ecdf = compute_ecdf(all_kl_fwd)
    kl_mean = float(np.mean(all_kl_fwd)) if all_kl_fwd else 0.0
    kl_rev_mean = float(np.mean(all_kl_rev)) if all_kl_rev else 0.0
    jsd_p95 = float(np.percentile(all_jsd, 95)) if all_jsd else 0.0
    dnll_mean = float(np.mean(all_delta_nll)) if all_delta_nll else 0.0

    artifacts: dict[str, Any] = {
        "kl_domains": {"mode": mode, "domains": domains_rows},
        "kl_ecdf": ecdf,
        "worst_token_flips": worst_sorted,
    }
    if base_entropies and cand_entropies:
        hi = max(max(base_entropies), max(cand_entropies), 0.1)
        bins = np.linspace(0.0, hi, 16)
        b_hist, _ = np.histogram(base_entropies, bins=bins)
        c_hist, _ = np.histogram(cand_entropies, bins=bins)
        centers = [round(float(0.5 * (bins[i] + bins[i + 1])), 3) for i in range(len(bins) - 1)]
        artifacts["reasoning_hist"] = {
            "think_tokens_bins": [],
            "think_counts_base": [],
            "think_counts_cand": [],
            "answer_tokens_bins": [],
            "answer_counts_base": [],
            "answer_counts_cand": [],
            "entropy_bins": centers,
            "entropy_base": [int(x) for x in b_hist],
            "entropy_cand": [int(x) for x in c_hist],
            "cjk_count": 0,
            "loop_count": 0,
        }

    return {
        "corpus": {
            "name": "stage0-5domain-builtin",
            "sha256": corpus_sha,
            "num_windows": num_windows,
            "scored_tokens": total_scored,
        },
        "summary_metrics": {
            "anchor_kl_fwd_mean": round(kl_mean, 6),
            "anchor_kl_rev_mean": round(kl_rev_mean, 6),
            "anchor_jsd_p95": round(jsd_p95, 6),
            "target_delta_nll": round(dnll_mean, 6),
            "top1_flip_rate_anchor": round(
                float(np.mean([d["top1_flip_rate"] for d in domains_rows])) if domains_rows else 0.0,
                4,
            ),
            "scored_tokens": total_scored,
        },
        "artifacts": artifacts,
    }
