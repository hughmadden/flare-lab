"""Zero-token Decision Lab (Raw vs PMI, valid_mass, ECE) & prefix-cache-friendly LaV scoring."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..client import FlareClient
from ..stats import expected_calibration_error

# Compact deterministic built-in calibration & fork benchmark (zero-token scoring)
BUILTIN_DECISION_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "cal_01_paris",
        "suffix": "Question: What is the capital of France?\nA) Lyon\nB) Paris\nC) Marseille\nD) Nice\nAnswer:",
        "options": ["A", "B", "C", "D"],
        "correct_idx": 1,
    },
    {
        "id": "cal_02_big_o",
        "suffix": "Question: What is the worst-case time complexity of binary search on a sorted array of n elements?\nA) O(1)\nB) O(n)\nC) O(log n)\nD) O(n log n)\nAnswer:",
        "options": ["A", "B", "C", "D"],
        "correct_idx": 2,
    },
    {
        "id": "cal_03_http",
        "suffix": "Question: Which HTTP status code indicates that authentication is required or invalid?\nA) 200\nB) 401\nC) 404\nD) 415\nAnswer:",
        "options": ["A", "B", "C", "D"],
        "correct_idx": 1,
    },
    {
        "id": "cal_04_kv_cache",
        "suffix": "Question: Why should an inference server hash the active LoRA adapter digest into its KV prefix-cache key?\nA) To speed up tokenization\nB) To prevent cross-adapter KV state leakage\nC) To reduce VRAM page size\nD) To disable rotary embeddings\nAnswer:",
        "options": ["A", "B", "C", "D"],
        "correct_idx": 1,
    },
    {
        "id": "cal_05_gibbs",
        "suffix": "Question: By Gibbs' inequality, the Kullback-Leibler divergence KL(P || Q) is always:\nA) Non-negative and zero iff P == Q\nB) Symmetric in P and Q\nC) Bounded above by 1 nat\nD) Negative for discrete distributions\nAnswer:",
        "options": ["A", "B", "C", "D"],
        "correct_idx": 0,
    },
    {
        "id": "cal_06_ortho",
        "suffix": "Question: Gram-Schmidt orthogonalizing direction u against v ensures that the resulting vector u_perp satisfies:\nA) u_perp . v = 1\nB) u_perp . v = 0\nC) ||u_perp|| = ||v||\nD) u_perp = -v\nAnswer:",
        "options": ["A", "B", "C", "D"],
        "correct_idx": 1,
    },
]


def run_decision_calibration(
    client: FlareClient,
    *,
    arm: dict[str, Any] | None = None,
    questions: list[dict[str, Any]] | None = None,
    prefix: str = "Select the single best answer letter (A, B, C, or D).\n\n",
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Score multiple-choice decision forks with zero decode tokens (Raw vs PMI + ECE)."""
    qset = questions or BUILTIN_DECISION_QUESTIONS
    arm_cfg = dict(arm or {})
    if progress_cb:
        progress_cb(0.15, "tokenizing decision prefix & options")

    prefix_ids = client.tokenize(prefix, add_bos=True)
    # Tokenize unconditional baseline for PMI prior P(option | neutral prefix)
    prior_prefix_ids = client.tokenize("Answer:", add_bos=True)

    payload_questions = []
    prior_questions = []
    for q in qset:
        suf_ids = client.tokenize(q["suffix"], add_bos=False)
        opt_ids = []
        for opt in q["options"]:
            variants: list[int] = []
            for text_variant in (f" {opt}", opt):
                tids = client.tokenize(text_variant, add_bos=False)
                if tids and tids[0] not in variants:
                    variants.append(tids[0])
            opt_ids.append(variants or [0])
        payload_questions.append({"suffix_ids": suf_ids, "option_token_ids": opt_ids})
        prior_questions.append({"suffix_ids": [], "option_token_ids": opt_ids})

    if progress_cb:
        progress_cb(0.45, f"scoring {len(qset)} zero-token decision forks")
    cond_res = client.decisions(
        {"prefix_ids": prefix_ids, "questions": payload_questions, **arm_cfg}
    )
    prior_res = client.decisions(
        {
            "prefix_ids": [],
            "reuse_prefix": False,
            "questions": [
                {
                    "suffix_ids": prior_prefix_ids,
                    "option_token_ids": prior_questions[0]["option_token_ids"],
                }
            ],
            **arm_cfg,
        }
    )

    prior_row = (prior_res.get("results") or prior_res.get("questions") or [{}])[0]
    prior_lps = _extract_option_logprobs(prior_row)

    cond_rows = cond_res.get("results") or cond_res.get("questions") or []
    scored_items: list[dict[str, Any]] = []
    confidences: list[float] = []
    correct_raw_list: list[bool] = []
    correct_pmi_list: list[bool] = []
    valid_masses: list[float] = []

    for q, row in zip(qset, cond_rows):
        lps = _extract_option_logprobs(row)
        if not lps:
            continue
        raw_probs = _softmax(lps)
        valid_mass = float(row.get("valid_mass", sum(math.exp(min(v, 0.0)) for v in lps)))
        valid_masses.append(valid_mass)

        if len(prior_lps) == len(lps):
            pmi_scores = [lp - plp for lp, plp in zip(lps, prior_lps)]
            pmi_probs = _softmax(pmi_scores)
        else:
            pmi_probs = raw_probs

        raw_pred = int(np.argmax(raw_probs))
        pmi_pred = int(np.argmax(pmi_probs))
        gold = int(q["correct_idx"])
        is_raw_ok = raw_pred == gold
        is_pmi_ok = pmi_pred == gold
        correct_raw_list.append(is_raw_ok)
        correct_pmi_list.append(is_pmi_ok)
        confidences.append(float(pmi_probs[pmi_pred]))

        scored_items.append(
            {
                "id": q["id"],
                "raw_p": round(float(raw_probs[gold]), 5),
                "pmi_p": round(float(pmi_probs[gold]), 5),
                "raw_pred": raw_pred,
                "pmi_pred": pmi_pred,
                "correct_idx": gold,
                "correct": is_pmi_ok,
                "raw_correct": is_raw_ok,
                "valid_mass": round(valid_mass, 5),
            }
        )

    cal = expected_calibration_error(confidences, correct_pmi_list, n_bins=10)
    raw_acc = float(np.mean(correct_raw_list)) if correct_raw_list else 0.0
    pmi_acc = float(np.mean(correct_pmi_list)) if correct_pmi_list else 0.0
    vm_mean = float(np.mean(valid_masses)) if valid_masses else 0.0

    artifact = {
        "ece": cal["ece"],
        "brier": cal["brier"],
        "raw_accuracy": round(raw_acc, 4),
        "pmi_accuracy": round(pmi_acc, 4),
        "valid_mass_mean": round(vm_mean, 4),
        "bins": cal["bins"],
        "questions": scored_items,
    }
    return {
        "summary_metrics": {
            "raw_accuracy": artifact["raw_accuracy"],
            "pmi_accuracy": artifact["pmi_accuracy"],
            "valid_mass_mean": artifact["valid_mass_mean"],
            "ece": artifact["ece"],
            "brier": artifact["brier"],
        },
        "artifacts": {"calibration_ece": artifact},
    }


def _extract_option_logprobs(row: dict[str, Any]) -> list[float]:
    if row.get("option_logprobs"):
        return [float(x) for x in row["option_logprobs"]]
    logits = row.get("option_logits")
    if logits:
        full_lse = row.get("full_logsumexp")
        if full_lse is not None:
            lse = float(full_lse)
            return [float(x) - lse for x in logits]
        return [float(x) for x in logits]
    return []


def _softmax(logits: list[float]) -> list[float]:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - float(np.max(arr))
    ex = np.exp(arr)
    return [float(x) for x in (ex / max(float(np.sum(ex)), 1e-30))]
