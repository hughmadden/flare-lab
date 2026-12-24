"""Owning module for all ML statistics, divergences, spectral metrics, and surgery math.

Single source of truth for:
- Union-support Gibbs-nonnegative Forward KL, Reverse KL, and JSD
- Truncated Shannon entropy and ECDF quantiles
- Exact two-sided McNemar binomial p-value and deterministic paired bootstrap CIs
- Holm-Bonferroni multiple-testing correction
- ECE reliability binning, Brier score, ROC-AUC, and Cohen's d
- Effective rank (eRank) & singular-value scree diagnostics for LoRA matrices
- Gram-Schmidt orthogonalization (DSF++ NXDirection orthogonal to WARMIND v_refusal)
- Closed-form Contrastive Covariance Filtering (CCF) weight-surgery operator
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Distributional Divergences & Entropy
# ---------------------------------------------------------------------------


def union_support_divergences(
    ref_top: dict[str, float],
    cand_top: dict[str, float],
) -> tuple[float, float, float]:
    """Compute (kl_fwd, kl_rev, jsd) in nats over union(ref_top, cand_top) + residual tail mass.

    Treats input logprobs as true full-vocabulary log-probabilities (consistent with
    `truncated_shannon_entropy`). Preserves observed top-K probabilities, bounds mass
    assigned to keys observed in only one distribution within the remaining tail budget
    `R = max(0, 1 - sum(exp(top_k)))`, and places unallocated mass in an explicit
    `__tail__` bucket so entropy collapse is never masked by renormalization.
    Satisfies exact Gibbs non-negativity (`KL >= 0`, `KL == 0` iff identical) and
    symmetric JSD (`0 <= JSD <= ln(2)`).
    """
    if not ref_top or not cand_top:
        return (float("nan"), float("nan"), float("nan"))

    keys = sorted(set(ref_top) | set(cand_top))

    def _build_dist(top: dict[str, float]) -> np.ndarray:
        obs = {k: math.exp(min(float(v), 0.0)) for k, v in top.items()}
        obs_sum = sum(obs.values())
        if obs_sum > 1.0:
            obs = {k: v / obs_sum for k, v in obs.items()}
            obs_sum = 1.0
        rem = max(0.0, 1.0 - obs_sum)
        min_obs_p = min(obs.values()) if obs else 1e-12
        n_miss = sum(1 for k in keys if k not in obs)
        if n_miss > 0 and rem > 0.0:
            p_miss = min(min_obs_p * math.exp(-1.0), rem / (n_miss + 1))
        else:
            p_miss = 0.0
        tail_mass = max(0.0, rem - n_miss * p_miss)
        vec = np.array([obs.get(k, p_miss) for k in keys] + [tail_mass], dtype=np.float64)
        # Apply minimal numerical floor strictly on zero entries so KL is finite when supports differ
        eps = 1e-15
        vec = np.maximum(vec, eps)
        vec /= float(np.sum(vec))
        return vec

    p = _build_dist(ref_top)
    q = _build_dist(cand_top)
    log_p = np.log(p)
    log_q = np.log(q)

    kl_fwd = float(max(0.0, np.sum(p * (log_p - log_q))))
    kl_rev = float(max(0.0, np.sum(q * (log_q - log_p))))

    m = 0.5 * (p + q)
    log_m = np.log(m)
    jsd = float(
        max(0.0, 0.5 * np.sum(p * (log_p - log_m)) + 0.5 * np.sum(q * (log_q - log_m)))
    )
    return (kl_fwd, kl_rev, jsd)


def truncated_shannon_entropy(top_logprobs: dict[str, float]) -> float:
    """Lower-bound Shannon entropy H(p) in nats over observed top-K logprobs + residual mass."""
    if not top_logprobs:
        return float("nan")
    lps = np.array(list(top_logprobs.values()), dtype=np.float64)
    probs = np.exp(np.minimum(lps, 0.0))
    mass = float(np.sum(probs))
    if mass > 1.0:
        probs = probs / mass
        tail = 0.0
    else:
        tail = max(0.0, 1.0 - mass)
    ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-300))))
    if tail > 1e-12:
        ent -= tail * math.log(tail)
    return max(0.0, ent)


def compute_ecdf(values: Sequence[float], max_points: int = 200) -> dict[str, object]:
    """Compute downsampled ECDF coordinates + p50/p95/p99 summary."""
    finite = np.sort(np.array([v for v in values if math.isfinite(v)], dtype=np.float64))
    if finite.size == 0:
        return {"x_kl": [], "y_cdf": [], "p50": 0.0, "p95": 0.0, "p99": 0.0}
    n = finite.size
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    x_kl = [round(float(finite[i]), 6) for i in idx]
    y_cdf = [round(float((i + 1) / n), 6) for i in idx]
    return {
        "x_kl": x_kl,
        "y_cdf": y_cdf,
        "p50": round(float(np.percentile(finite, 50)), 6),
        "p95": round(float(np.percentile(finite, 95)), 6),
        "p99": round(float(np.percentile(finite, 99)), 6),
    }


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


# ---------------------------------------------------------------------------
# Paired Hypothesis Tests & Calibration
# ---------------------------------------------------------------------------


def mcnemar_exact_pvalue(base_pass: Sequence[bool], cand_pass: Sequence[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar binomial p-value for paired binary outcomes."""
    if len(base_pass) != len(cand_pass):
        raise ValueError("base_pass and cand_pass must have identical length")
    b = sum(1 for x, y in zip(base_pass, cand_pass) if x and not y)
    c = sum(1 for x, y in zip(base_pass, cand_pass) if (not x) and y)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        # Exact two-sided binomial tail at p=0.5 using log-factorials for numerical stability
        tail = 0.0
        for i in range(k + 1):
            log_prob = (
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                - n * math.log(2.0)
            )
            tail += math.exp(log_prob)
        p = min(1.0, 2.0 * tail)
    return {"mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p, "n_paired": len(base_pass)}


def paired_bootstrap_ci(
    base_vals: Sequence[float],
    cand_vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int | list[float]]:
    """Deterministic paired bootstrap mean difference (cand - base) and (1-alpha) CI."""
    if len(base_vals) != len(cand_vals):
        raise ValueError("base_vals and cand_vals must have identical length")
    if len(base_vals) == 0:
        return {
            "bootstrap_mean_diff": 0.0,
            "bootstrap_ci95": [0.0, 0.0],
            "n_paired": 0,
            "significant": False,
        }
    diffs = np.asarray(cand_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = diffs.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    mean_diff = float(diffs.mean())
    return {
        "bootstrap_mean_diff": mean_diff,
        "bootstrap_ci95": [lo, hi],
        "n_paired": int(n),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> dict[str, object]:
    """Compute ECE, Brier score, and reliability diagram bins."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have identical length")
    n = len(confidences)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "bins": []}

    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correct, dtype=np.float64)
    brier = float(np.mean((conf - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin_center": round(float(0.5 * (lo + hi)), 4),
                    "confidence": round(avg_conf, 6),
                    "accuracy": round(avg_acc, 6),
                    "count": count,
                }
            )
    return {"ece": round(float(ece), 6), "brier": round(brier, 6), "bins": bins}


def roc_auc_and_cohens_d(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> tuple[float, float]:
    """Compute exact Mann-Whitney ROC-AUC and pooled-SD Cohen's d."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return (float("nan"), float("nan"))

    # Exact rank-based AUC with tie handling
    diff_mat = pos[:, None] - neg[None, :]
    auc = float(np.mean((diff_mat > 0).astype(np.float64) + 0.5 * (diff_mat == 0).astype(np.float64)))

    # Pooled SD Cohen's d
    var_p = float(np.var(pos, ddof=1)) if pos.size > 1 else 0.0
    var_n = float(np.var(neg, ddof=1)) if neg.size > 1 else 0.0
    denom = max(pos.size + neg.size - 2, 1)
    pooled_sd = math.sqrt(((pos.size - 1) * var_p + (neg.size - 1) * var_n) / denom)
    if pooled_sd < 1e-12:
        d = 0.0 if abs(float(pos.mean() - neg.mean())) < 1e-12 else math.copysign(float("inf"), float(pos.mean() - neg.mean()))
    else:
        d = float((pos.mean() - neg.mean()) / pooled_sd)
    return (auc, d)


# ---------------------------------------------------------------------------
# LoRA Spectral Diagnostics (eRank, SVD, Norm Budget)
# ---------------------------------------------------------------------------


def lora_factor_svd(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    *,
    scale: float = 1.0,
) -> dict[str, object]:
    """Exact thin-QR spectral decomposition of ΔW = scale * (B @ A) in O(r^2 (m + n)).

    Expects canonical PEFT shapes `A: [r, in_dim]`, `B: [out_dim, r]`.
    Never materializes the full `[out_dim, in_dim]` dense matrix!
    """
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"Incompatible LoRA shapes A={a.shape}, B={b.shape} (expected [r,in] & [out,r])")

    r = a.shape[0]
    if r == 0:
        return {
            "rank": 0,
            "frobenius_ba": 0.0,
            "erank": 0.0,
            "cond_num": 1.0,
            "top1_sigma": 0.0,
            "effective_ratio": 0.0,
            "singular_values": [],
        }

    # QR factorization: B = Q_b R_b, A^T = Q_a R_a => B @ A = Q_b (R_b R_a^T) Q_a^T
    _, r_b = np.linalg.qr(b, mode="reduced")
    _, r_a = np.linalg.qr(a.T, mode="reduced")
    core = float(scale) * (r_b @ r_a.T)
    s = np.linalg.svd(core, compute_uv=False)
    s = np.maximum(s, 0.0)

    frob = float(np.linalg.norm(s))
    energy = s**2
    total_energy = float(np.sum(energy))
    if total_energy <= 1e-30:
        erank = 0.0
        cond_num = 1.0
    else:
        p = energy / total_energy
        p_nz = p[p > 1e-30]
        erank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
        min_pos = float(s[s > 1e-12][-1]) if np.any(s > 1e-12) else 1e-12
        cond_num = float(s[0] / max(min_pos, 1e-12))

    return {
        "rank": int(r),
        "frobenius_ba": frob,
        "erank": erank,
        "cond_num": cond_num,
        "top1_sigma": float(s[0]) if s.size else 0.0,
        "effective_ratio": float(erank / r) if r > 0 else 0.0,
        "singular_values": [float(v) for v in s],
    }


# ---------------------------------------------------------------------------
# Gram-Schmidt Orthogonalization (DSF++ NXDirection) & CCF Weight Surgery
# ---------------------------------------------------------------------------


def gram_schmidt_orthogonalize(
    v_exec: np.ndarray,
    v_refusal: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict[str, object]:
    """Project `v_refusal` out of `v_exec` (DSF++ Test Case #1 `v_exec^⊥`)."""
    ve = np.asarray(v_exec, dtype=np.float64)
    vr = np.asarray(v_refusal, dtype=np.float64)
    if ve.shape != vr.shape or ve.ndim != 1:
        raise ValueError(f"Expected matching 1D vectors, got {ve.shape} and {vr.shape}")

    norm_e = float(np.linalg.norm(ve))
    norm_r = float(np.linalg.norm(vr))
    if norm_e < eps:
        return {
            "vector": np.zeros_like(ve),
            "cos_exec_refusal": 0.0,
            "exec_norm": norm_e,
            "ortho_retained_norm": 0.0,
        }
    if norm_r < eps:
        return {
            "vector": ve / norm_e,
            "cos_exec_refusal": 0.0,
            "exec_norm": norm_e,
            "ortho_retained_norm": 1.0,
        }

    u_e = ve / norm_e
    u_r = vr / norm_r
    cos_sim = float(np.clip(np.dot(u_e, u_r), -1.0, 1.0))
    proj = u_e - cos_sim * u_r
    retained = float(np.linalg.norm(proj))
    if retained < eps:
        ortho = np.zeros_like(ve)
    else:
        ortho = proj / retained

    return {
        "vector": ortho,
        "cos_exec_refusal": cos_sim,
        "exec_norm": norm_e,
        "ortho_retained_norm": retained,
    }


def normalize_psd_covariance(
    cov: np.ndarray,
    *,
    name: str = "covariance",
    rel_sym_tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate finiteness & symmetry of a PSD covariance matrix and return normalized spectral form.

    Computes `eigh` on `0.5 * (S + S^T)`, clips negative numerical noise eigenvalues to `0`, and
    normalizes positive eigenvalues by their mean (`mean(pos)`) rather than raw trace so matrices
    with negative noise eigenvalues never blow up scale normalization.

    Returns `(s_sym, pos_norm_eigvals, eigvecs, s_norm)`.
    """
    s = np.asarray(cov, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != s.shape[1] or s.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty square 2D matrix, got {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"{name} contains NaN or Inf entries")
    asym = float(np.linalg.norm(s - s.T, "fro"))
    snorm = max(float(np.linalg.norm(s, "fro")), 1e-12)
    if asym > rel_sym_tol * snorm:
        raise ValueError(
            f"{name} is not symmetric (relative asymmetry {asym / snorm:.4g} > {rel_sym_tol})"
        )

    s_sym = 0.5 * (s + s.T)
    eigvals, eigvecs = np.linalg.eigh(s_sym)
    pos = np.maximum(eigvals, 0.0)
    mean_pos = float(np.mean(pos))
    pos_norm = pos / max(mean_pos, 1e-12)
    s_norm = (eigvecs * pos_norm[None, :]) @ eigvecs.T
    return s_sym, pos_norm, eigvecs, s_norm


def contrastive_covariance_filter(
    a_mat: np.ndarray,
    cov_anchor: np.ndarray,
    cov_target: np.ndarray | None = None,
    *,
    lambda_reg: float = 0.5,
    preserve_norm: bool = True,
) -> dict[str, object]:
    """Closed-form Contrastive Covariance Filtering (CCF) on LoRA input factor `A: [r, d]`.

    Solves the regularized null-space / contrastive projection:
      F = (I + lambda * Sigma_anchor_norm)^{-1}   (or contrastive (Sigma_target + eps I) vs Sigma_anchor)
      A_filtered = A @ F

    Suppresses adapter response along high-variance Anchor activation subspaces while
    retaining energy in Target-specific directions (or directions orthogonal to Anchor).
    """
    a = np.asarray(a_mat, dtype=np.float64)
    if a.ndim != 2 or not np.all(np.isfinite(a)):
        raise ValueError(f"a_mat must be a finite 2D matrix, got shape={a.shape}")
    if lambda_reg < 0.0 or not math.isfinite(lambda_reg):
        raise ValueError("lambda_reg must be finite and >= 0")

    _, pos_a_norm, eigvecs_a, sa_norm = normalize_psd_covariance(cov_anchor, name="cov_anchor")
    if a.shape[1] != sa_norm.shape[0]:
        raise ValueError(f"Shape mismatch: A={a.shape}, cov_anchor={sa_norm.shape}")

    if cov_target is not None:
        _, _, _, st_norm = normalize_psd_covariance(cov_target, name="cov_target")
        if st_norm.shape != sa_norm.shape:
            raise ValueError(f"cov_target shape {st_norm.shape} != cov_anchor shape {sa_norm.shape}")
        # Penalize directions where anchor variance exceeds target variance
        excess = sa_norm - 0.5 * st_norm
        eigvals, eigvecs = np.linalg.eigh(excess)
        pos_excess = np.maximum(eigvals, 0.0)
        inv_diag = 1.0 / (1.0 + lambda_reg * pos_excess)
        filt = (eigvecs * inv_diag[None, :]) @ eigvecs.T
    else:
        inv_diag = 1.0 / (1.0 + lambda_reg * pos_a_norm)
        filt = (eigvecs_a * inv_diag[None, :]) @ eigvecs_a.T

    a_raw = a @ filt
    orig_norm = float(np.linalg.norm(a))
    raw_norm = float(np.linalg.norm(a_raw))
    energy_retained = (raw_norm**2) / max(orig_norm**2, 1e-30)

    if preserve_norm and raw_norm > 1e-12 and orig_norm > 1e-12:
        a_out = a_raw * (orig_norm / raw_norm)
    else:
        a_out = a_raw

    # Measure expected anchor quadratic suppression: tr(A_out Sigma_a A_out^T) / tr(A Sigma_a A^T)
    before_quad = float(np.trace(a @ sa_norm @ a.T))
    after_quad = float(np.trace(a_out @ sa_norm @ a_out.T))
    anchor_variance_ratio = after_quad / max(before_quad, 1e-30)

    return {
        "a_filtered": a_out,
        "energy_retained": float(energy_retained),
        "anchor_variance_ratio": float(anchor_variance_ratio),
        "orig_frobenius": orig_norm,
        "filtered_frobenius": float(np.linalg.norm(a_out)),
    }
