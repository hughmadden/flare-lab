"""Causal Attribution runners: FULL Activation Patching, DLA, Logit Lens, Matched-Norm Knockout & Held-Out Steering."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..client import FlareClient
from ..stats import roc_auc_and_cohens_d


def run_matched_norm_knockout(
    client: FlareClient,
    *,
    prompt: str,
    layer: int,
    direction: list[float],
    target_name: str = "direction",
    n_random: int = 8,
    seed: int = 42,
    arm: dict[str, Any] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run direction knockout against N matched-norm random orthogonal controls."""
    arm_cfg = dict(arm or {})
    toks = client.tokenize(prompt, add_bos=True)
    probe = client.probe()

    if probe["capabilities"].get("knockout_eval"):
        if progress_cb:
            progress_cb(0.3, "running server-side knockout_eval")
        res = client.knockout_eval(
            {
                "token_ids": toks,
                "start_pos": 1,
                "layer": layer,
                "direction": direction,
                "n_random": n_random,
                "seed": seed,
                **arm_cfg,
            }
        )
        artifact = {
            "target_name": target_name,
            "layer": layer,
            "target_delta_nll": round(float(res["target_delta_nll"]), 6),
            "random_samples": [round(float(x), 6) for x in res["random_delta_nlls"]],
            "random_mean": round(float(res["random_mean"]), 6),
            "random_std": round(float(res["random_std"]), 6),
            "causal_ratio": round(float(res["causal_ratio"]), 4),
            "z_score": round(float(res["z_score"]), 4),
            "n_seeds": int(len(res["random_delta_nlls"])),
        }
        return {
            "summary_metrics": {
                "target_delta_nll": artifact["target_delta_nll"],
                "causal_ratio": artifact["causal_ratio"],
                "knockout_z_score": artifact["z_score"],
            },
            "artifacts": {"knockout": artifact},
        }

    # Wave 1 fallback via /admin/observatory/nll + /admin/observatory/patched_forward
    u = np.asarray(direction, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-12:
        raise ValueError("Knockout direction vector must be non-zero")
    u = u / u_norm

    if progress_cb:
        progress_cb(0.1, "computing baseline NLL")
    base_nll = float(client.nll({"token_ids": toks, "start_pos": 1, **arm_cfg})["nll"])

    def _run_ablate(vec: np.ndarray) -> float:
        out = client.patched_forward(
            {
                "token_ids": toks,
                "patch_layer": layer,
                "patch_layer_end": layer,
                "patch_pos": -1,
                "patch_mode": "directional_ablate",
                "delta_vec": [float(x) for x in vec],
                "return_logits": True,
                "logits_pos": len(toks) - 2,
                **arm_cfg,
            }
        )
        if "nll" in out:
            return float(out["nll"]) - base_nll
        logits = out.get("logits")
        if logits is not None and len(toks) >= 2:
            arr = np.asarray(logits, dtype=np.float64).ravel()
            target_id = int(toks[-1])
            if 0 <= target_id < arr.size:
                m = float(np.max(arr))
                lse = m + math.log(float(np.sum(np.exp(arr - m))))
                last_nll = -(float(arr[target_id]) - lse)
                return last_nll - base_nll
        return 0.0

    if progress_cb:
        progress_cb(0.25, "running target direction knockout")
    target_dnll = _run_ablate(u)

    rng = np.random.default_rng(seed)
    random_samples: list[float] = []
    for i in range(n_random):
        if progress_cb:
            progress_cb(0.3 + 0.65 * ((i + 1) / max(n_random, 1)), f"random control {i + 1}/{n_random}")
        r = rng.standard_normal(u.shape[0])
        r = r - float(np.dot(r, u)) * u
        r_norm = float(np.linalg.norm(r))
        if r_norm < 1e-12:
            continue
        random_samples.append(_run_ablate(r / r_norm))

    r_mean = float(np.mean(random_samples)) if random_samples else 0.0
    r_std = float(np.std(random_samples, ddof=1)) if len(random_samples) > 1 else 0.0
    causal_ratio = target_dnll / max(abs(r_mean), 1e-9)
    z_score = (target_dnll - r_mean) / max(r_std, 1e-9)

    artifact = {
        "target_name": target_name,
        "layer": layer,
        "target_delta_nll": round(target_dnll, 6),
        "random_samples": [round(x, 6) for x in random_samples],
        "random_mean": round(r_mean, 6),
        "random_std": round(r_std, 6),
        "causal_ratio": round(causal_ratio, 4),
        "z_score": round(z_score, 4),
        "n_seeds": len(random_samples),
    }
    return {
        "summary_metrics": {
            "target_delta_nll": artifact["target_delta_nll"],
            "causal_ratio": artifact["causal_ratio"],
            "knockout_z_score": artifact["z_score"],
        },
        "artifacts": {"knockout": artifact},
    }


def evaluate_heldout_steering_scores(
    *,
    concept_name: str,
    layer: int,
    train_pos_vecs: np.ndarray,
    train_neg_vecs: np.ndarray,
    holdout_pos_vecs: np.ndarray,
    holdout_neg_vecs: np.ndarray,
    collateral_anchor_kl: float = 0.0,
) -> dict[str, Any]:
    """Strict train/held-out split concept-direction validation (eliminates in-sample bias)."""
    direction = train_pos_vecs.mean(axis=0) - train_neg_vecs.mean(axis=0)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        raise ValueError("Train positive and negative centroids are identical")
    u = direction / norm

    train_auc, _ = roc_auc_and_cohens_d(train_pos_vecs @ u, train_neg_vecs @ u)
    holdout_auc, holdout_d = roc_auc_and_cohens_d(holdout_pos_vecs @ u, holdout_neg_vecs @ u)

    artifact = {
        "concept_name": concept_name,
        "layer": layer,
        "train_auc": round(float(train_auc), 4),
        "holdout_auc": round(float(holdout_auc), 4),
        "holdout_cohens_d": round(float(holdout_d), 4) if math.isfinite(holdout_d) else 0.0,
        "collateral_anchor_kl": round(float(collateral_anchor_kl), 6),
        "n_train": int(train_pos_vecs.shape[0] + train_neg_vecs.shape[0]),
        "n_holdout": int(holdout_pos_vecs.shape[0] + holdout_neg_vecs.shape[0]),
    }
    return {
        "direction": u,
        "summary_metrics": {
            "train_auc": artifact["train_auc"],
            "holdout_auc": artifact["holdout_auc"],
            "holdout_cohens_d": artifact["holdout_cohens_d"],
            "anchor_kl_fwd_mean": artifact["collateral_anchor_kl"],
        },
        "artifacts": {"steering_holdout": artifact},
    }


def build_dla_waterfall(
    *,
    target_token: str,
    foil_token: str,
    layers: list[int],
    base_layer_logits: list[float],
    cand_layer_logits: list[float],
) -> dict[str, Any]:
    """Compute per-layer Direct Logit Attribution (base, candidate, and differential delta)."""
    base_d = [round(float(base_layer_logits[0]), 5)]
    cand_d = [round(float(cand_layer_logits[0]), 5)]
    for i in range(1, len(layers)):
        base_d.append(round(float(base_layer_logits[i] - base_layer_logits[i - 1]), 5))
        cand_d.append(round(float(cand_layer_logits[i] - cand_layer_logits[i - 1]), 5))
    diff_d = [round(c - b, 5) for b, c in zip(base_d, cand_d)]
    return {
        "target_token": target_token,
        "foil_token": foil_token,
        "layers": layers,
        "base_delta": base_d,
        "cand_delta": cand_d,
        "diff_delta": diff_d,
    }
