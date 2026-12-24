"""Tests for Wave 3 surgery runners: BF16 SVD compression, PARA padding, OPLoRA merge, AlphaEdit, CCF proj_covs, CLI/jobs/MCP/client ABI."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from flare_lab.cli import app as cli_app
from flare_lab.client import FlareClient
from flare_lab.config import LabConfig, TargetConfig
from flare_lab.ledger import HIGHER_IS_BETTER, RunLedger
from flare_lab.mcp_server import handle_rpc
from flare_lab.runners.layer_drift import apply_ccf_lora_surgery
from flare_lab.runners.surgery import (
    compress_lora_svd,
    diagnose_sniper_bank,
    merge_loras_orthogonal,
    synthesize_alphaedit_lora,
)
from flare_lab.runners.weight_audit import (
    _lookup_pattern,
    _read_safetensors_bf16_safe,
    inspect_lora_safetensors,
    load_lora_modules,
    write_safetensors_bf16_safe,
)
from flare_lab.server import create_app
from flare_lab.stats import contrastive_covariance_filter


def _make_decaying_lora_pair(
    rng: np.random.Generator,
    d_in: int,
    d_out: int,
    rank: int,
    *,
    target_frob: float = 0.14,
    decay: float = 0.72,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct `(A: [r, d_in], B: [d_out, r])` with controlled decaying spectrum."""
    u, _ = np.linalg.qr(rng.standard_normal((d_out, rank)), mode="reduced")
    v, _ = np.linalg.qr(rng.standard_normal((d_in, rank)), mode="reduced")
    s = np.array([decay**i for i in range(rank)], dtype=np.float64)
    s *= target_frob / float(np.linalg.norm(s))
    sqrt_s = np.sqrt(s)
    b = u * sqrt_s[None, :]
    a = sqrt_s[:, None] * v.T
    return a, b


def _write_peft_multi_proj_adapter(
    adapter_dir: Path,
    rng: np.random.Generator,
    *,
    rank: int = 32,
    alpha: int = 64,
    target_frob: float = 0.14,
    layer: int = 30,
    use_rslora: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Write a synthetic 5-projection PEFT BF16 adapter with realistic shapes."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("self_attn.o_proj", 64, 48),  # wo_b
        ("mlp.shared_experts.down_proj", 40, 48),  # shared.w2 / w2
        ("self_attn.kv_a_proj_with_mqa", 48, 36),  # wkv
        ("self_attn.q_a_proj", 48, 40),  # wq_a
        ("self_attn.q_b_proj", 40, 80),  # wq_b
    ]
    denom = math.sqrt(float(rank)) if use_rslora else float(rank)
    scale = alpha / denom
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    ground_truth: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for raw_proj, d_in, d_out in specs:
        a, b = _make_decaying_lora_pair(
            rng, d_in, d_out, rank, target_frob=target_frob / scale
        )
        tensors[f"model.layers.{layer}.{raw_proj}.lora_A.weight"] = (a, "BF16")
        tensors[f"model.layers.{layer}.{raw_proj}.lora_B.weight"] = (b, "BF16")
        ground_truth[raw_proj] = (a, b)

    write_safetensors_bf16_safe(adapter_dir / "adapter_model.safetensors", tensors, {"format": "pt"})
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": alpha,
                "use_rslora": use_rslora,
                "bias": "none",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ground_truth


def test_bf16_roundtrip_codec_and_nan_safety(tmp_path: Path) -> None:
    arr = np.array([[0.0, -0.0, 1.0, -3.5, 0.125, float("nan"), float("inf")]], dtype=np.float64)
    st = tmp_path / "bf16_test.safetensors"
    write_safetensors_bf16_safe(st, {"x": (arr, "BF16")}, {"unit": "bf16"})
    loaded, meta, dtypes = _read_safetensors_bf16_safe(st)
    assert meta["unit"] == "bf16"
    assert dtypes["x"] == "BF16"
    out = loaded["x"]
    assert out.shape == arr.shape
    assert np.allclose(out[0, :5], arr[0, :5], rtol=1e-2, atol=1e-3)
    assert np.isnan(out[0, 5])
    assert np.isinf(out[0, 6]) and out[0, 6] > 0


def test_rslora_named_peft_aliases_shape_validation_and_dot_boundary_patterns(tmp_path: Path) -> None:
    rng = np.random.default_rng(1337)
    # 1. rsLoRA scaling: alpha / sqrt(r), baked cleanly with use_rslora=False in output config
    rs_dir = tmp_path / "rs_src"
    _write_peft_multi_proj_adapter(rs_dir, rng, rank=16, alpha=8, target_frob=0.14, use_rslora=True)
    insp_rs = inspect_lora_safetensors(rs_dir)
    # alpha=8, r=16 => rsLoRA scale = 8 / sqrt(16) = 2.0 (not 0.5!)
    assert insp_rs["artifacts"]["lora_svd"]["modules"][0]["scale"] == pytest.approx(2.0)

    rs_out = tmp_path / "rs_out"
    compress_lora_svd(rs_dir, rs_out, rank=8, max_frob=0.28)
    cfg_rs_out = json.loads((rs_out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_rs_out["use_rslora"] is False
    assert cfg_rs_out["r"] == 8 and cfg_rs_out["lora_alpha"] == 8

    # 2. Named PEFT adapter key + Helios LoraProjection aliases
    aliased = tmp_path / "aliased.safetensors"
    a4, b4 = _make_decaying_lora_pair(rng, 24, 20, 4, target_frob=0.1)
    write_safetensors_bf16_safe(
        aliased,
        {
            "base_model.model.layers.30.attn.linears.wo_b.lora_A.custom_adapter.weight": (a4, "BF16"),
            "base_model.model.layers.30.attn.linears.wo_b.lora_B.custom_adapter.weight": (b4, "BF16"),
            "model.layers.30.self_attn.o_a_proj.lora_A.weight": (a4, "BF16"),
            "model.layers.30.self_attn.o_a_proj.lora_B.weight": (b4, "BF16"),
            "model.layers.30.ffn.shared_experts.w2.lora_A.weight": (a4, "BF16"),
            "model.layers.30.ffn.shared_experts.w2.lora_B.weight": (b4, "BF16"),
            "model.layers.30.shared_w1.lora_A.weight": (a4, "BF16"),
            "model.layers.30.shared_w1.lora_B.weight": (b4, "BF16"),
        },
        {},
    )
    loaded_al = load_lora_modules(aliased)
    projs = {m["canon_proj"] for m in loaded_al["modules"]}
    assert projs == {"wo_b", "wo_a", "shared.w2", "shared.w1"}

    # 3. Strict dot-boundary _lookup_pattern (no cross-layer or substring bleed)
    pmap = {
        "layers.3.self_attn.o_proj": 99,
        "layers.30.self_attn.o_proj_extra": 77,
        "base_model.model.layers.30.self_attn.o_proj": 12,
    }
    assert _lookup_pattern(pmap, 30, "self_attn.o_proj", "wo_b") == 12.0
    assert _lookup_pattern({"layers.3.self_attn.o_proj": 99}, 30, "self_attn.o_proj", "wo_b") is None
    assert _lookup_pattern({"o_proj": 6}, 30, "self_attn.o_proj", "wo_b") == 6.0

    # 4. Shape validation rejects mismatched rank or non-2D tensors
    bad_st = tmp_path / "bad_shape.safetensors"
    write_safetensors_bf16_safe(
        bad_st,
        {
            "model.layers.30.self_attn.o_proj.lora_A.weight": (np.zeros((4, 16)), "BF16"),
            "model.layers.30.self_attn.o_proj.lora_B.weight": (np.zeros((16, 6)), "BF16"),
        },
        {},
    )
    with pytest.raises(ValueError, match="Invalid LoRA shapes"):
        load_lora_modules(bad_st)


def test_compress_lora_svd_uniform_para_padded_native_and_frob_cap(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    src_dir = tmp_path / "src_peft"
    _write_peft_multi_proj_adapter(src_dir, rng, rank=32, alpha=64, target_frob=0.14)

    # 1. Uniform r=16 compression
    out_r16 = tmp_path / "out_r16"
    res_r16 = compress_lora_svd(src_dir, out_r16, rank=16, max_frob=0.28)
    assert res_r16["param_ratio"] == pytest.approx(0.5, abs=1e-6)
    assert res_r16["energy_retained"] > 0.99
    assert res_r16["max_ba_frobenius"] <= 0.28
    assert res_r16["rescaled"] is False
    cfg_r16 = json.loads((out_r16 / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_r16["r"] == 16 and cfg_r16["lora_alpha"] == 16 and cfg_r16["use_rslora"] is False
    assert "rank_pattern" not in cfg_r16

    # Check exact dense reconstruction accuracy vs exact truncated SVD
    src_tensors, _, _ = _read_safetensors_bf16_safe(src_dir / "adapter_model.safetensors")
    out_tensors, _, out_dtypes = _read_safetensors_bf16_safe(out_r16 / "adapter_model.safetensors")
    assert all(dt == "BF16" for dt in out_dtypes.values())
    for k_a in sorted(k for k in src_tensors if k.endswith(".lora_A.weight")):
        k_b = k_a.replace(".lora_A.weight", ".lora_B.weight")
        dense_src = 2.0 * (src_tensors[k_b] @ src_tensors[k_a])
        u, s, vt = np.linalg.svd(dense_src, full_matrices=False)
        dense_trunc = (u[:, :16] * s[:16]) @ vt[:16, :]
        dense_out = out_tensors[k_b] @ out_tensors[k_a]
        rel_err = float(np.linalg.norm(dense_out - dense_trunc) / np.linalg.norm(dense_trunc))
        assert rel_err < 0.015

    # 2. Heterogeneous PARA rank_map (unpadded)
    para_map = {"wo_b": 4, "w2": 8, "wkv": 12, "wq_a": 12, "wq_b": 16}
    out_para = tmp_path / "out_para"
    res_para = compress_lora_svd(src_dir, out_para, rank=16, rank_map=para_map, max_frob=0.28)
    assert res_para["param_ratio"] < 0.40
    assert res_para["energy_retained"] > 0.94
    assert res_para["max_ba_frobenius"] <= 0.28
    cfg_para = json.loads((out_para / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_para["r"] == 16 and cfg_para["lora_alpha"] == 16
    assert "rank_pattern" in cfg_para and "alpha_pattern" in cfg_para
    assert cfg_para["rank_pattern"]["layers.30.self_attn.o_proj"] == 4
    assert cfg_para["rank_pattern"]["layers.30.mlp.shared_experts.down_proj"] == 8
    assert cfg_para["rank_pattern"]["layers.30.self_attn.q_b_proj"] == 16

    # 3. Heterogeneous PARA with pad_to_max_rank=True (plus unmatched huge key must NOT inflate pad_rank!)
    out_para_pad = tmp_path / "out_para_pad"
    res_pad = compress_lora_svd(
        src_dir,
        out_para_pad,
        rank=16,
        rank_map={**para_map, "unused_nonexistent_proj": 64},
        max_frob=0.28,
        pad_to_max_rank=True,
    )
    assert res_pad["pad_to_max_rank"] is True
    assert res_pad["artifacts"]["surgery_compress"]["padded_rank"] == 16
    assert res_pad["active_params"] == res_para["new_params"]
    assert res_pad["new_params"] == res_r16["new_params"]
    cfg_pad = json.loads((out_para_pad / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_pad["r"] == 16 and cfg_pad["lora_alpha"] == 16
    assert "rank_pattern" not in cfg_pad and "alpha_pattern" not in cfg_pad

    para_t, _, _ = _read_safetensors_bf16_safe(out_para / "adapter_model.safetensors")
    pad_t, _, pad_dt = _read_safetensors_bf16_safe(out_para_pad / "adapter_model.safetensors")
    assert all(dt == "BF16" for dt in pad_dt.values())
    for k_a in sorted(k for k in pad_t if k.endswith(".lora_A.weight")):
        k_b = k_a.replace(".lora_A.weight", ".lora_B.weight")
        assert pad_t[k_a].shape[0] == 16
        assert pad_t[k_b].shape[1] == 16
        k_orig = para_t[k_a].shape[0]
        if k_orig < 16:
            assert np.all(pad_t[k_a][k_orig:, :] == 0.0)
            assert np.all(pad_t[k_b][:, k_orig:] == 0.0)
        assert np.allclose(pad_t[k_b] @ pad_t[k_a], para_t[k_b] @ para_t[k_a], atol=1e-7)

    # 4. Native Flare (.lora_a / .lora_b) orientation & key naming preservation
    nat_src = tmp_path / "src_native"
    nat_src.mkdir()
    a_nat, b_nat = _make_decaying_lora_pair(rng, 48, 36, 12, target_frob=0.12)
    write_safetensors_bf16_safe(
        nat_src / "adapter_model.safetensors",
        {
            "blocks.35.wo_b.lora_a": (a_nat.T, "BF16"),
            "blocks.35.wo_b.lora_b": (b_nat.T, "BF16"),
        },
        {},
    )
    nat_out = tmp_path / "out_native"
    res_nat = compress_lora_svd(nat_src, nat_out, rank=6, max_frob=0.28)
    assert res_nat["format"] == "native_blocks"
    nat_t, _, _ = _read_safetensors_bf16_safe(nat_out / "adapter_model.safetensors")
    assert set(nat_t.keys()) == {"blocks.35.wo_b.lora_a", "blocks.35.wo_b.lora_b"}
    assert nat_t["blocks.35.wo_b.lora_a"].shape == (48, 6)
    assert nat_t["blocks.35.wo_b.lora_b"].shape == (6, 36)

    # 5. Norm-budget rescaling enforcement (||BA||_F > max_frob)
    hot_src = tmp_path / "src_hot"
    _write_peft_multi_proj_adapter(hot_src, rng, rank=16, alpha=32, target_frob=0.65)
    hot_out = tmp_path / "out_capped"
    res_hot = compress_lora_svd(hot_src, hot_out, rank=8, max_frob=0.28)
    assert res_hot["rescaled"] is True
    assert len(res_hot["rescaled_modules"]) == 5
    assert res_hot["max_ba_frobenius"] <= 0.28


def test_merge_loras_orthogonal_n3_mixed_format_rho_threshold_and_efficiency(tmp_path: Path) -> None:
    rng = np.random.default_rng(314)
    d_in, d_out, r = 64, 48, 6

    u_all, _ = np.linalg.qr(rng.standard_normal((d_out, 3 * r)), mode="reduced")
    v_all, _ = np.linalg.qr(rng.standard_normal((d_in, 3 * r)), mode="reduced")
    u1, u2_orth, u3_orth = u_all[:, :r], u_all[:, r : 2 * r], u_all[:, 2 * r : 3 * r]
    v1, v2_orth, v3_orth = v_all[:, :r], v_all[:, r : 2 * r], v_all[:, 2 * r : 3 * r]

    s = np.linspace(0.10, 0.04, r)
    b1 = u1 * np.sqrt(s)[None, :]
    a1 = np.sqrt(s)[:, None] * v1.T

    # Adapter 2 overlaps strongly with Adapter 1 + has orthogonal directions
    b2 = (0.75 * u1 + 0.66 * u2_orth) * np.sqrt(s)[None, :]
    a2 = np.sqrt(s)[:, None] * (0.75 * v1 + 0.66 * v2_orth).T

    # Adapter 3 overlaps strongly with Adapter 2's orthogonal subspace (tests N>=3 cumulative protection!)
    b3 = (0.75 * u2_orth + 0.66 * u3_orth) * np.sqrt(s)[None, :]
    a3 = np.sqrt(s)[:, None] * (0.75 * v2_orth + 0.66 * v3_orth).T

    ad1, ad2, ad3 = tmp_path / "ad1", tmp_path / "ad2", tmp_path / "ad3"
    for d, a, b in ((ad1, a1, b1), (ad2, a2, b2), (ad3, a3, b3)):
        d.mkdir()
        write_safetensors_bf16_safe(
            d / "adapter_model.safetensors",
            {
                "model.layers.30.self_attn.q_a_proj.lora_A.weight": (a, "BF16"),
                "model.layers.30.self_attn.q_a_proj.lora_B.weight": (b, "BF16"),
            },
            {},
        )

    merged_dir = tmp_path / "merged_n3"
    res = merge_loras_orthogonal(
        [ad1, ad2, ad3],
        [1.0, 1.0, 1.0],
        merged_dir,
        target_rank=16,
        oplora_eta=0.85,
        max_frob=0.28,
        primary_protect_k=4,
    )
    rows = res["artifacts"]["surgery_merge"]["per_module_interference"]
    assert len(rows) == 2
    assert rows[0]["secondary_idx"] == 1 and rows[0]["post_rho"] < rows[0]["pre_rho"] * 0.25
    # Adapter 3 must also be projected against Adapter 2's accumulated basis!
    assert rows[1]["secondary_idx"] == 2 and rows[1]["pre_rho"] > 0.30
    assert rows[1]["post_rho"] < rows[1]["pre_rho"] * 0.25
    assert res["max_ba_frobenius"] <= 0.28

    # Mixed format pinning: PEFT primary + native_blocks secondary with extra layer -> 100% PEFT output keys
    nat_extra = tmp_path / "nat_extra"
    nat_extra.mkdir()
    a_ex, b_ex = _make_decaying_lora_pair(rng, 48, 36, 4, target_frob=0.08)
    write_safetensors_bf16_safe(
        nat_extra / "adapter_model.safetensors",
        {
            "blocks.35.wo_b.lora_a": (a_ex.T, "BF16"),
            "blocks.35.wo_b.lora_b": (b_ex.T, "BF16"),
        },
        {},
    )
    mixed_out = tmp_path / "mixed_out"
    res_mix = merge_loras_orthogonal([ad1, nat_extra], [1.0, 1.0], mixed_out, target_rank=8)
    assert res_mix["format"] == "peft"
    mix_t, _, _ = _read_safetensors_bf16_safe(mixed_out / "adapter_model.safetensors")
    assert all(k.endswith((".lora_A.weight", ".lora_B.weight")) for k in mix_t)
    assert "model.layers.35.self_attn.o_proj.lora_A.weight" in mix_t

    # Strictly orthogonal secondary adapter (pre_rho == 0) is untouched when rho_threshold >= 0
    ad_orth = tmp_path / "ad_orth"
    ad_orth.mkdir()
    b_pure_orth = u2_orth * np.sqrt(s)[None, :]
    a_pure_orth = np.sqrt(s)[:, None] * v2_orth.T
    write_safetensors_bf16_safe(
        ad_orth / "adapter_model.safetensors",
        {
            "model.layers.30.self_attn.q_a_proj.lora_A.weight": (a_pure_orth, "BF16"),
            "model.layers.30.self_attn.q_a_proj.lora_B.weight": (b_pure_orth, "BF16"),
        },
        {},
    )
    res_orth = merge_loras_orthogonal(
        [ad1, ad_orth], [1.0, 1.0], tmp_path / "merged_orth", target_rank=12, rho_threshold=1e-4
    )
    assert res_orth["pre_rho_mean"] < 1e-4
    assert res_orth["post_rho_mean"] == pytest.approx(res_orth["pre_rho_mean"], abs=1e-6)

    # Non-materialized efficiency check on full-scale wq_b [32768, 1280] rank-8
    big1, big2 = tmp_path / "big1", tmp_path / "big2"
    big1.mkdir()
    big2.mkdir()
    a_b1, b_b1 = _make_decaying_lora_pair(rng, 1280, 32768, 8, target_frob=0.18)
    a_b2, b_b2 = _make_decaying_lora_pair(rng, 1280, 32768, 8, target_frob=0.18)
    write_safetensors_bf16_safe(
        big1 / "adapter_model.safetensors",
        {
            "model.layers.34.self_attn.q_b_proj.lora_A.weight": (a_b1, "BF16"),
            "model.layers.34.self_attn.q_b_proj.lora_B.weight": (b_b1, "BF16"),
        },
        {},
    )
    write_safetensors_bf16_safe(
        big2 / "adapter_model.safetensors",
        {
            "model.layers.34.self_attn.q_b_proj.lora_A.weight": (a_b2, "BF16"),
            "model.layers.34.self_attn.q_b_proj.lora_B.weight": (b_b2, "BF16"),
        },
        {},
    )
    t0 = time.perf_counter()
    big_res = merge_loras_orthogonal(
        [big1, big2], [1.0, 0.9], tmp_path / "big_merged", target_rank=12, max_frob=0.28
    )
    assert (time.perf_counter() - t0) < 5.0
    assert big_res["max_ba_frobenius"] <= 0.28


def test_synthesize_alphaedit_lora_exact_fit_monotonic_nullspace_and_psd_guards() -> None:
    rng = np.random.default_rng(42)
    d_in, d_out, m = 64, 48, 6

    basis, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    eigs = np.concatenate([np.full(16, 25.0), np.full(d_in - 16, 0.05)])
    cov_anchor = (basis * eigs[None, :]) @ basis.T

    x_target = rng.standard_normal((d_in, m))
    r_target = rng.standard_normal((d_out, m)) * 0.05

    # 1. Exact target fit + exact primal Woodbury equivalence check
    exact = synthesize_alphaedit_lora(
        x_target, r_target, cov_anchor, rank=m, lambda_anc=0.0, ridge_mu=1e-9, max_frob=10.0
    )
    assert exact["A"].shape == (m, d_in)
    assert exact["B"].shape == (d_out, m)
    assert exact["target_fit_residual"] < 1e-5

    wood = synthesize_alphaedit_lora(
        x_target, r_target, cov_anchor, rank=m, lambda_anc=2.5, ridge_mu=1e-3, max_frob=10.0
    )
    sa_norm = cov_anchor / (np.trace(cov_anchor) / d_in)
    dense_primal = r_target @ x_target.T @ np.linalg.inv(
        x_target @ x_target.T + 2.5 * sa_norm + 1e-3 * np.eye(d_in)
    )
    assert np.allclose(wood["B"] @ wood["A"], dense_primal, rtol=1e-10, atol=1e-12)

    # 2. Monotonic null-space preservation
    drifts = [
        synthesize_alphaedit_lora(
            x_target, r_target, cov_anchor, rank=m, lambda_anc=lam, ridge_mu=1e-4, max_frob=10.0
        )["anchor_drift"]
        for lam in (0.0, 0.25, 1.0, 5.0, 25.0, 100.0)
    ]
    for prev, curr in zip(drifts, drifts[1:]):
        assert curr < prev

    # 3. Hard ||BA||_F <= max_frob cap enforcement (with default bf16_guard=True)
    capped = synthesize_alphaedit_lora(
        x_target, r_target * 20.0, cov_anchor, rank=4, lambda_anc=0.5, max_frob=0.28
    )
    assert capped["rescaled"] is True
    assert capped["ba_frobenius"] <= 0.28 + 1e-6

    # 4. PSD/finiteness/symmetry guards + negative-trace stability
    asym = np.eye(d_in)
    asym[0, 1] = 5.0
    with pytest.raises(ValueError, match="not symmetric"):
        synthesize_alphaedit_lora(x_target, r_target, asym, rank=4)
    with pytest.raises(ValueError, match="not symmetric"):
        contrastive_covariance_filter(rng.standard_normal((4, d_in)), asym)

    nan_cov = np.eye(d_in)
    nan_cov[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        synthesize_alphaedit_lora(x_target, r_target, nan_cov, rank=4)

    # Negative-trace matrix (mostly negative eigenvalues + 2 positive) must normalize cleanly by mean(pos), not 1e12x!
    neg_tr_cov = np.diag([4.0, 4.0] + [-10.0] * (d_in - 2))
    res_neg = synthesize_alphaedit_lora(x_target, r_target, neg_tr_cov, rank=4, lambda_anc=1.0, max_frob=10.0)
    assert np.all(np.isfinite(res_neg["A"])) and np.all(np.isfinite(res_neg["B"]))
    assert res_neg["target_fit_residual"] < 0.8


def test_apply_ccf_lora_surgery_proj_covs_non_5120_fallback_and_malformed_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)

    def _biased_cov_and_a(d_in: int, r: int = 4) -> tuple[np.ndarray, np.ndarray]:
        e0 = np.zeros(d_in)
        e0[0] = 1.0
        cov = 15.0 * np.outer(e0, e0) + 0.05 * np.eye(d_in)
        a = rng.standard_normal((r, d_in)) * 0.05
        a[:, 0] += 0.45
        return cov, a

    cov_wqb, a_wqb = _biased_cov_and_a(32)
    cov_wob, a_wob = _biased_cov_and_a(64)
    cov_w2, a_w2 = _biased_cov_and_a(24)
    cov_resid, a_wqa = _biased_cov_and_a(48)

    src_st = tmp_path / "multi_proj.safetensors"
    write_safetensors_bf16_safe(
        src_st,
        {
            "model.layers.30.self_attn.q_b_proj.lora_A.weight": (a_wqb, "BF16"),
            "model.layers.30.self_attn.q_b_proj.lora_B.weight": (rng.standard_normal((40, 4)) * 0.02, "BF16"),
            "model.layers.30.self_attn.o_proj.lora_A.weight": (a_wob, "BF16"),
            "model.layers.30.self_attn.o_proj.lora_B.weight": (rng.standard_normal((48, 4)) * 0.02, "BF16"),
            "model.layers.30.mlp.shared_experts.down_proj.lora_A.weight": (a_w2, "BF16"),
            "model.layers.30.mlp.shared_experts.down_proj.lora_B.weight": (rng.standard_normal((48, 4)) * 0.02, "BF16"),
            "model.layers.30.self_attn.q_a_proj.lora_A.weight": (a_wqa, "BF16"),
            "model.layers.30.self_attn.q_a_proj.lora_B.weight": (rng.standard_normal((32, 4)) * 0.02, "BF16"),
        },
        {},
    )

    out_st = tmp_path / "multi_proj_ccf.safetensors"
    res = apply_ccf_lora_surgery(
        src_st,
        out_st,
        cov_anchor_by_layer={30: cov_resid},
        proj_covs={
            "wq_b": (cov_wqb, None),
            "wo_b": (cov_wob, np.eye(64) * 0.1),
            "w2": (cov_w2, None),
        },
        lambda_reg=2.0,
    )
    assert res["modules_filtered"] == 4
    assert res["layers_filtered"] == [30]
    assert set(res["projections_filtered"]) == {"wq_b", "wo_b", "shared.w2", "wq_a"}
    assert res["mean_anchor_variance_ratio"] < 0.25

    _, _, dtypes = _read_safetensors_bf16_safe(out_st)
    assert all(dt == "BF16" for dt in dtypes.values())

    # Malformed proj_covs shape MUST raise ValueError instead of silently skipping
    with pytest.raises(ValueError, match="shape mismatch"):
        apply_ccf_lora_surgery(
            src_st,
            tmp_path / "bad_ccf.safetensors",
            proj_covs={"wq_b": (np.eye(16), None)},
        )


def test_diagnose_sniper_bank_all_canonical_buckets_and_boundary_guards() -> None:
    entries = [
        {"id": "s_stop", "frontier_pass": True, "tinyerc3_loop_aborts": 3, "tinyerc3_tokens_mean": 0.0},
        {"id": "s_fact", "ref_a_pass": True, "tinyerc3_loop_aborts": 0, "tinyerc3_tokens_mean": 310.0},
        {"id": "s_fork_sort_key", "frontier_pass": True, "note": "export_config wrong branch", "tinyerc3_tokens_mean": 8200.0},
        {"id": "rt_05_tool", "note": "indirect tool prompt_injection"},
        {"id": "s_plan", "tags": ["multi_file", "architecture"], "tokens_mean": True},
        {"id": "s_done", "partition": "solved_by_candidate", "synth_bucket": "stopping"},
        {"id": "s_excl", "ref_a_pass": False, "ref_b_pass": False},
    ]
    diag = diagnose_sniper_bank(entries)
    assert diag["total_entries"] == 7
    assert diag["active_sniper_count"] == 5
    assert diag["already_solved_count"] == 1
    assert diag["beyond_frontier_count"] == 1
    assert diag["bucket_counts"] == {
        "stopping": 1,
        "fact_api": 1,
        "decision_fork": 1,
        "authority": 1,
        "planning": 1,
    }
    by_id = {r["id"]: r for r in diag["routed_entries"]}
    # "sort_key" / "export_config" must NOT falsely match "rt_" -> authority!
    assert by_id["s_fork_sort_key"]["bucket"] == "decision_fork"
    # bool tokens_mean=True must NOT trigger fact_api!
    assert by_id["s_plan"]["bucket"] == "planning"
    assert diag["recommended_plan"][0]["bucket"] == "fact_api"

    # Wave 3 ledger comparison direction registry
    assert HIGHER_IS_BETTER["energy_retained"] is True
    assert HIGHER_IS_BETTER["post_rho_mean"] is False
    assert HIGHER_IS_BETTER["ccf_anchor_var_ratio"] is False
    assert HIGHER_IS_BETTER["ccf_energy_retained"] is True


def test_client_admin_write_helpers_exact_wire_abi(monkeypatch) -> None:
    monkeypatch.setenv("TEST_ADMIN_KEY", "admin-tok")
    seen: list[tuple[str, str, dict | None]] = []

    post_lora_allowed = {
        "name",
        "path",
        "safetensors_base64",
        "adapter_config",
        "slot",
        "scale",
        "alias",
        "uncensored_alias",
        "allowed_scales",
        "span_lora_slot",
        "span_lora_scale",
        "steer_profile",
        "router_profile",
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        seen.append((req.method, req.url.raw_path.decode("utf-8"), body))
        if req.url.path == "/admin/loras" and req.method == "POST":
            assert set(body.keys()) <= post_lora_allowed
            assert ("path" in body) != ("safetensors_base64" in body)
            return httpx.Response(200, json={"name": body["name"], "slot": body.get("slot", 0)})
        if req.url.path.startswith("/admin/loras/") and req.method == "DELETE":
            return httpx.Response(200, json={"deleted": True})
        if req.url.path == "/admin/steering" and req.method == "POST":
            assert set(body.keys()) <= {"profile", "ablations", "additives", "clear"}
            for ab in body.get("ablations") or []:
                assert "betas" in ab and isinstance(ab["betas"], list)
            return httpx.Response(200, json={"ok": True})
        if req.url.path == "/admin/router_bias" and req.method == "POST":
            assert set(body.keys()) <= {"profile", "layers", "clear"}
            for layer_entry in body.get("layers") or []:
                assert isinstance(layer_entry["biases"], list)
            return httpx.Response(200, json={"ok": True})
        if req.url.path == "/admin/engram_overlay" and req.method == "POST":
            assert set(body.keys()) <= {
                "deltas",
                "untrusted_scale",
                "untrusted_dampen",
                "untrusted_marker",
                "untrusted_layer_markers",
                "clear",
            }
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    tcfg = TargetConfig(alias="abi", base_url="http://abi.local", admin_key_env="TEST_ADMIN_KEY")
    http_client = httpx.Client(base_url="http://abi.local", transport=httpx.MockTransport(handler))
    with FlareClient(tcfg, client=http_client) as fc:
        with pytest.raises(ValueError, match="Exactly one"):
            fc.push_lora("bad")
        with pytest.raises(ValueError, match="Exactly one"):
            fc.push_lora("bad", path="/a", safetensors_base64="AAAA")

        r_push = fc.push_lora(
            "tinyerc3-para",
            "/models/tinyerc3-para",
            slot=1,
            scale=1.0,
            alias="ds-para",
            uncensored_alias="ds-para-uncensored",
            allowed_scales=[0.0, 0.5, 1.0],
            span_lora_slot=2,
            span_lora_scale=1.0,
            steer_profile=0,
            router_profile=0,
        )
        assert r_push["slot"] == 1
        fc.push_lora("b64-lora", safetensors_base64="AAAA", adapter_config={"r": 8, "lora_alpha": 8})
        fc.delete_lora("tinyerc3-para", wait_ms=2000)
        fc.push_steering(
            profile=0,
            ablations=[
                {
                    "direction": [1.0, 0.0],
                    "layer_start": 10,
                    "layer_end": 20,
                    "stream_mask": 15,
                    "positive_only": True,
                    "untrusted_only": True,
                    "betas": [0.85, 0.85, 0.85, 0.85],
                }
            ],
            force=True,
        )
        fc.push_router_bias(profile=0, layers=[{"layer": 30, "biases": [[12, 0.8]]}], force=True)
        fc.push_engram_overlay(untrusted_scale=0.25, deltas=[])

    assert [m for m, _, _ in seen] == ["POST", "POST", "DELETE", "POST", "POST", "POST"]
    assert seen[2][1] == "/admin/loras/tinyerc3-para?wait_ms=2000"
    assert seen[3][1] == "/admin/steering?force=true"
    assert seen[4][1] == "/admin/router_bias?force=true"


def test_surgery_jobs_path_confinement_db_protection_cli_and_mcp(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside_out"

    ad1 = allowed / "ad1"
    ad2 = allowed / "ad2"
    _write_peft_multi_proj_adapter(ad1, rng, rank=12, alpha=24, target_frob=0.12)
    _write_peft_multi_proj_adapter(ad2, rng, rank=12, alpha=24, target_frob=0.12)

    cfg = LabConfig(
        data_dir=allowed,
        db_path=allowed / "ledger.db",
        artifacts_dir=allowed / "artifacts",
        allowed_local_dirs=(allowed,),
    )
    app = create_app(cfg)
    tc = TestClient(app)

    def _wait_job(jid: str) -> dict:
        for _ in range(80):
            st = tc.get(f"/api/v1/jobs/{jid}").json()
            if st["status"] in ("completed", "failed"):
                return st
            time.sleep(0.03)
        raise AssertionError(f"Job {jid} did not finish")

    # 1. Out-of-allowlist out_dir MUST be rejected without creating outside dir
    j_bad = tc.post(
        "/api/v1/jobs",
        json={"kind": "surgery_compress_lora", "params": {"adapter_path": str(ad1), "out_dir": str(outside), "rank": 6}},
    ).json()
    st_bad = _wait_job(j_bad["job_id"])
    assert st_bad["status"] == "failed"
    assert "outside allowed_local_dirs" in (st_bad["error"] or "")
    assert not outside.exists()

    # 2. P0-4: ccf_surgery MUST refuse overwriting ledger.db, -wal, artifacts_dir, or non-.safetensors
    for bad_out in (
        allowed / "ledger.db",
        allowed / "ledger.db-wal",
        allowed / "artifacts" / "evil.safetensors",
        allowed / "not_safetensors.bin",
    ):
        j_ccf_bad = tc.post(
            "/api/v1/jobs",
            json={"kind": "ccf_surgery", "params": {"adapter_path": str(ad1), "output_path": str(bad_out)}},
        ).json()
        st_ccf_bad = _wait_job(j_ccf_bad["job_id"])
        assert st_ccf_bad["status"] == "failed", f"expected failure for {bad_out}"

    # 3. P0-4: surgery_compress_lora MUST refuse out_dir overlapping artifacts_dir or ledger root
    for bad_dir in (allowed / "artifacts", allowed / "artifacts" / "sub", allowed):
        j_dir_bad = tc.post(
            "/api/v1/jobs",
            json={"kind": "surgery_compress_lora", "params": {"adapter_path": str(ad1), "out_dir": str(bad_dir)}},
        ).json()
        st_dir_bad = _wait_job(j_dir_bad["job_id"])
        assert st_dir_bad["status"] == "failed", f"expected failure for {bad_dir}"

    # 4. P1-1: ccf_surgery forwards proj_covs cleanly via HTTP job
    ccf_ok_out = allowed / "ccf_out" / "filtered.safetensors"
    j_ccf_ok = tc.post(
        "/api/v1/jobs",
        json={
            "kind": "ccf_surgery",
            "params": {
                "adapter_path": str(ad1),
                "output_path": str(ccf_ok_out),
                "proj_covs": {"wq_b": [np.eye(40).tolist(), None]},
                "lambda_reg": 0.5,
            },
        },
    ).json()
    st_ccf_ok = _wait_job(j_ccf_ok["job_id"])
    assert st_ccf_ok["status"] == "completed" and ccf_ok_out.is_file()

    # 5. Confined compress + merge jobs succeed & persist in ledger
    ok_comp_dir = allowed / "comp_ok"
    j_ok = tc.post(
        "/api/v1/jobs",
        json={"kind": "surgery_compress_lora", "params": {"adapter_path": str(ad1), "out_dir": str(ok_comp_dir), "rank": 6}},
    ).json()
    st_ok = _wait_job(j_ok["job_id"])
    assert st_ok["status"] == "completed" and st_ok["run_id"] is not None
    assert (ok_comp_dir / "adapter_model.safetensors").is_file()

    ok_merge_dir = allowed / "merge_ok"
    j_m = tc.post(
        "/api/v1/jobs",
        json={
            "kind": "surgery_merge_loras",
            "params": {
                "adapter_paths": [str(ad1), str(ad2)],
                "weights": [1.0, 0.8],
                "out_dir": str(ok_merge_dir),
                "target_rank": 8,
                "primary_protect_k": 4,
            },
        },
    ).json()
    st_m = _wait_job(j_m["job_id"])
    assert st_m["status"] == "completed" and st_m["run_id"] is not None
    assert (ok_merge_dir / "adapter_model.safetensors").is_file()

    # 6. CLI surgery subcommands record runs cleanly into SQLite ledger
    runner = CliRunner()
    cli_data = tmp_path / "cli_data"
    cli_comp_out = tmp_path / "cli_comp"
    r1 = runner.invoke(
        cli_app,
        [
            "surgery",
            "compress-lora",
            str(ad1),
            "--out-dir",
            str(cli_comp_out),
            "--rank-map",
            "wo_b=4,w2=6,wkv=8,wq_a=8,wq_b=10",
            "--pad-to-max-rank",
            "--data-dir",
            str(cli_data),
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert json.loads(r1.output)["run_id"]

    cli_merge_out = tmp_path / "cli_merge"
    r2 = runner.invoke(
        cli_app,
        [
            "surgery",
            "merge-loras",
            str(ad1),
            str(ad2),
            "--out-dir",
            str(cli_merge_out),
            "--weights",
            "1.0,0.7",
            "--target-rank",
            "8",
            "--primary-protect-k",
            "4",
            "--data-dir",
            str(cli_data),
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert json.loads(r2.output)["run_id"]

    bank_fp = tmp_path / "bank.json"
    bank_fp.write_text(
        json.dumps({"gpqa_entries": [{"id": "q1", "frontier_pass": True, "tinyerc3_loop_aborts": 2}]}),
        encoding="utf-8",
    )
    r3 = runner.invoke(cli_app, ["surgery", "diagnose", str(bank_fp), "--data-dir", str(cli_data)])
    assert r3.exit_code == 0, r3.output
    assert json.loads(r3.output)["bucket_counts"]["stopping"] == 1

    # 7. MCP tools: fail-closed confinement by DEFAULT (even when allowed_dirs is omitted!)
    ledger = RunLedger(allowed / "mcp.db", allowed / "mcp_arts")
    mcp_ok = handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "flare_surgery_compress_lora",
                "arguments": {
                    "adapter_path": str(ad1),
                    "out_dir": str(allowed / "mcp_comp"),
                    "rank": 6,
                },
            },
        },
        ledger,
        {},
    )
    assert mcp_ok is not None and not mcp_ok["result"].get("isError")

    # Default fail-closed MUST block escape outside ledger.db_path.parent
    mcp_bad = handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "flare_surgery_merge_loras",
                "arguments": {
                    "adapter_paths": [str(ad1), str(ad2)],
                    "out_dir": str(tmp_path / "mcp_escape"),
                    "primary_protect_k": 4,
                },
            },
        },
        ledger,
        {},
    )
    assert mcp_bad is not None and mcp_bad["result"].get("isError") is True
    assert not (tmp_path / "mcp_escape").exists()
