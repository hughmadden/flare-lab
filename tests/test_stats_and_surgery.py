"""Unit tests for statistics, divergences, LoRA SVD, Gram-Schmidt, and CCF weight surgery."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from flare_lab.runners.layer_drift import apply_ccf_lora_surgery, extract_nx_orthogonal_directions
from flare_lab.runners.weight_audit import inspect_lora_safetensors
from flare_lab.stats import (
    compute_ecdf,
    contrastive_covariance_filter,
    expected_calibration_error,
    gram_schmidt_orthogonalize,
    holm_bonferroni,
    lora_factor_svd,
    mcnemar_exact_pvalue,
    paired_bootstrap_ci,
    roc_auc_and_cohens_d,
    truncated_shannon_entropy,
    union_support_divergences,
)


def test_union_support_divergences_identities() -> None:
    p = {"10": -0.2, "20": -2.0, "30": -4.0}
    kl_f, kl_r, jsd = union_support_divergences(p, p)
    assert kl_f == pytest.approx(0.0, abs=1e-12)
    assert kl_r == pytest.approx(0.0, abs=1e-12)
    assert jsd == pytest.approx(0.0, abs=1e-12)

    q = {"10": -1.5, "20": -0.4, "40": -3.0}
    kl_f2, kl_r2, jsd2 = union_support_divergences(p, q)
    kl_f_swap, kl_r_swap, jsd_swap = union_support_divergences(q, p)
    assert kl_f2 > 0.0 and kl_r2 > 0.0 and jsd2 > 0.0
    assert kl_f2 == pytest.approx(kl_r_swap, rel=1e-9)
    assert jsd2 == pytest.approx(jsd_swap, rel=1e-9)
    assert jsd2 <= math.log(2.0) + 1e-9


def test_entropy_and_ecdf() -> None:
    # Uniform 4-way distribution has entropy ln(4)
    unif = {str(i): -math.log(4.0) for i in range(4)}
    assert truncated_shannon_entropy(unif) == pytest.approx(math.log(4.0), abs=1e-6)
    ecdf = compute_ecdf([0.01, 0.02, 0.05, 0.10, 0.50])
    assert ecdf["p50"] == pytest.approx(0.05, abs=1e-6)
    assert len(ecdf["x_kl"]) == 5


def test_mcnemar_bootstrap_holm_and_calibration() -> None:
    base = [True, False, False, False, False, False, False, False, False, False]
    cand = [True, True, True, True, True, True, True, True, True, False]
    mc = mcnemar_exact_pvalue(base, cand)
    assert mc["mcnemar_b"] == 0 and mc["mcnemar_c"] == 8
    assert mc["mcnemar_p"] == pytest.approx(2.0 * (0.5**8), rel=1e-9)

    bs = paired_bootstrap_ci([0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], seed=7)
    assert bs["bootstrap_mean_diff"] == pytest.approx(0.4, abs=1e-9)
    assert bs["significant"] is True

    adj = holm_bonferroni([0.04, 0.01, 0.20])
    assert adj == pytest.approx([0.08, 0.03, 0.20], rel=1e-9)

    cal = expected_calibration_error([0.9, 0.9, 0.1, 0.1], [True, True, False, False], n_bins=5)
    assert cal["ece"] == pytest.approx(0.1, abs=1e-6)

    auc, d = roc_auc_and_cohens_d([3.0, 4.0, 5.0], [0.0, 1.0, 2.0])
    assert auc == pytest.approx(1.0)
    assert d > 2.5


def test_lora_svd_exact_against_dense() -> None:
    rng = np.random.default_rng(123)
    r, d_in, d_out = 8, 64, 48
    a = rng.standard_normal((r, d_in)) * 0.05
    b = rng.standard_normal((d_out, r)) * 0.05
    scale = 2.0

    dense = scale * (b @ a)
    dense_s = np.linalg.svd(dense, compute_uv=False)[:r]
    thin = lora_factor_svd(a, b, scale=scale)
    assert thin["frobenius_ba"] == pytest.approx(float(np.linalg.norm(dense, "fro")), rel=1e-9)
    assert np.allclose(thin["singular_values"], dense_s, rtol=1e-8)
    assert 1.0 <= float(thin["erank"]) <= r


def test_gram_schmidt_and_ccf_surgery(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    ve = rng.standard_normal(32)
    vr = rng.standard_normal(32)
    gs = gram_schmidt_orthogonalize(ve, vr)
    u_ortho = gs["vector"]
    assert abs(float(np.dot(u_ortho, vr / np.linalg.norm(vr)))) < 1e-10
    assert float(np.linalg.norm(u_ortho)) == pytest.approx(1.0, abs=1e-10)

    nx = extract_nx_orthogonal_directions({10: ve, 20: ve * 2}, {10: vr, 20: vr})
    assert nx["artifact"]["layers"] == [10, 20]

    # CCF must strictly reduce anchor quadratic exposure on anchor-aligned subspace
    d = 16
    anchor_dir = np.zeros(d)
    anchor_dir[0] = 1.0
    cov_a = 10.0 * np.outer(anchor_dir, anchor_dir) + 0.05 * np.eye(d)
    a_mat = rng.standard_normal((4, d))
    a_mat[:, 0] += 3.0  # heavy overlap with anchor subspace
    ccf = contrastive_covariance_filter(a_mat, cov_a, lambda_reg=2.0, preserve_norm=True)
    assert float(ccf["anchor_variance_ratio"]) < 0.25

    # End-to-end safetensors inspect + CCF write (PEFT & native blocks)
    st_path = tmp_path / "adapter_model.safetensors"
    b_mat = rng.standard_normal((16, 4)).astype(np.float32) * 0.02
    save_file(
        {
            "model.layers.30.self_attn.q_a_proj.lora_A.weight": a_mat.astype(np.float32),
            "model.layers.30.self_attn.q_a_proj.lora_B.weight": b_mat,
        },
        str(st_path),
    )
    insp = inspect_lora_safetensors(st_path, override_scale=2.0)
    assert insp["artifacts"]["lora_svd"]["num_modules"] == 1
    assert insp["artifacts"]["lora_svd"]["projections"] == ["wq_a"]

    out_st = tmp_path / "adapter_ccf.safetensors"
    surg = apply_ccf_lora_surgery(st_path, out_st, cov_anchor_by_layer={30: cov_a}, lambda_reg=2.0)
    assert out_st.is_file()
    assert surg["layers_filtered"] == [30]
    assert surg["mean_anchor_variance_ratio"] < 0.25


def test_native_blocks_lora_inspector(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    st_path = tmp_path / "native.safetensors"
    # Native layout stores A:[in,r], B:[r,out]
    save_file(
        {
            "blocks.35.wo_b.lora_a": (rng.standard_normal((32, 4)) * 0.01).astype(np.float32),
            "blocks.35.wo_b.lora_b": (rng.standard_normal((4, 24)) * 0.01).astype(np.float32),
        },
        str(st_path),
    )
    insp = inspect_lora_safetensors(st_path)
    svd = insp["artifacts"]["lora_svd"]
    assert svd["format"] == "native_blocks"
    assert svd["layers"] == [35]
    assert svd["projections"] == ["wo_b"]
    assert svd["modules"][0]["rank"] == 4
