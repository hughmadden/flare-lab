"""Weight synthesis, SVD compression, orthogonal OPLoRA/TSV-M merging, AlphaEdit, and sniper routing.

Pure NumPy + stdlib implementation (zero Torch dependency). Reuses the canonical BF16 safetensors
codec and LoRA module inspector from `weight_audit.py` and PSD covariance math from `stats.py`.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..stats import normalize_psd_covariance
from .weight_audit import (
    DEFAULT_MAX_ADAPTER_BYTES,
    inspect_lora_safetensors,
    load_lora_modules,
    resolve_proj_lookup,
    write_safetensors_bf16_safe,
)

CANONICAL_SNIPER_BUCKETS: tuple[str, ...] = (
    "stopping",
    "fact_api",
    "decision_fork",
    "authority",
    "planning",
)

SNIPER_BUCKET_RECIPES: dict[str, dict[str, str]] = {
    "stopping": {
        "tier": "Tier S0 -> Tier S1",
        "tier_s0": "ReFT 4-stream stopping steer (L30..37) + TinyERC3 scale sweep",
        "tier_s1": "Boundary-30 Goldilocks Focal Same-Prompt Triplet DPO + Anchor KL + CCF",
        "target_socket": "steer_profile / req_lora_slot",
    },
    "fact_api": {
        "tier": "Tier S0",
        "tier_s0": "CPU Shadow Engram (EngramEdit L1/L14, 0 B VRAM) or AlphaEdit null-space LoRA (wo_b, shared.w2)",
        "tier_s1": "Avoid Tier S1 LoRA for isolated facts; Boundary-30 OPSD only for new DSL/paradigm",
        "target_socket": "engram_overlay / req_lora_slot",
    },
    "decision_fork": {
        "tier": "Tier S0 -> Tier S1",
        "tier_s0": "SteerMoE sparse 40x384 router logit bias (30 KiB) + ReFT 4-stream vector at peak causal layer",
        "tier_s1": "Boundary-30 Reverse-KL OPSD + Focal DPO + full-projection CCF",
        "target_socket": "router_profile / steer_profile / req_lora_slot",
    },
    "authority": {
        "tier": "Tier S0 + L1/L4 Defense-in-Depth -> Tier S1",
        "tier_s0": (
            "NonSignedGuard CSPRNG Spotlight + span-masked NXDirection v_exec^perp "
            "(|cos(v_refusal)| < 1e-6) + Engram untrusted_dampen + CaMeL host tool gate"
        ),
        "tier_s1": "Boundary-20/30 Meta SecAlign span_lora_slot (r=16) with WARMIND retention + CCF",
        "target_socket": "span_lora_slot + steer_profile + engram_overlay + host_gate",
    },
    "planning": {
        "tier": "Tier S1",
        "tier_s0": "Quick sanity check only: TinyERC3 scale sweep + SteerMoE coding-expert bias",
        "tier_s1": (
            "Boundary-30 Focal Triplet DPO + Reverse-KL OPSD "
            "(32-64x verified siblings, r=16 on wq_b/wo_b/wq_a/wkv/shared.w2) + OPLoRA + CCF"
        ),
        "target_socket": "req_lora_slot (TSV-M + OPLoRA merged)",
    },
}

# Preserve safe non-secret PEFT metadata fields when writing derived adapter_config.json
_SAFE_CFG_KEYS: tuple[str, ...] = (
    "peft_type",
    "task_type",
    "base_model_name_or_path",
    "target_modules",
    "bias",
    "lora_dropout",
    "fan_in_fan_out",
    "modules_to_save",
    "inference_mode",
)

# Canonical projection -> PEFT suffix used when normalizing secondary-only modules to PEFT format
_CANON_TO_PEFT_SUFFIX: dict[str, str] = {
    "wq_a": "self_attn.q_a_proj",
    "wq_b": "self_attn.q_b_proj",
    "wkv": "self_attn.kv_a_proj_with_mqa",
    "wkv_b": "self_attn.kv_b_proj",
    "wo_a": "self_attn.o_a_proj",
    "wo_b": "self_attn.o_proj",
    "shared.w1": "mlp.shared_experts.gate_proj",
    "shared.w3": "mlp.shared_experts.up_proj",
    "shared.w2": "mlp.shared_experts.down_proj",
    "w1": "mlp.gate_proj",
    "w3": "mlp.up_proj",
    "w2": "mlp.down_proj",
}

_AUTH_PREFIX_RE = re.compile(r"(?:^|[^a-z0-9])(?:rt|inj)_")
_NON_FRONTIER_PASS_PREFIXES: tuple[str, ...] = (
    "stock",
    "base",
    "baseline",
    "cand",
    "candidate",
    "target",
    "tinyerc3",
    "model",
)


def _bf16_roundtrip(arr: np.ndarray) -> np.ndarray:
    """Simulate IEEE-754 RNE FP32 -> BF16 -> FP64 to verify post-quantization Frobenius norms."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    u16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        u16 = np.where(is_nan, np.uint16(0x7FC0), u16)
    return ((u16.astype(np.uint32) << np.uint32(16)).view(np.float32)).astype(np.float64)


def _thin_qr_frobenius(b_mat: np.ndarray, a_mat: np.ndarray, scale: float = 1.0) -> float:
    """Exact matrix-free Frobenius norm `||scale * B @ A||_F` in `O(r^2 (d_in + d_out))`."""
    if a_mat.shape[0] == 0 or b_mat.shape[1] == 0 or scale == 0.0:
        return 0.0
    _, r_b = np.linalg.qr(b_mat, mode="reduced")
    _, r_a = np.linalg.qr(a_mat.T, mode="reduced")
    return float(abs(scale) * np.linalg.norm(r_b @ r_a.T, "fro"))


def _split_symmetric_with_frob_cap(
    q_b: np.ndarray,
    u_k: np.ndarray,
    s_k: np.ndarray,
    vt_k: np.ndarray,
    q_a: np.ndarray,
    *,
    max_frob: float,
    bf16_guard: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Construct balanced `(B_new, A_new)` enforcing `||B_new @ A_new||_F <= max_frob` post-BF16."""
    s_work = np.maximum(np.asarray(s_k, dtype=np.float64), 0.0).copy()
    frob = float(np.linalg.norm(s_work))
    rescaled = False
    if frob > max_frob:
        margin = 0.994 if bf16_guard else 1.0
        s_work *= (max_frob * margin) / frob
        rescaled = True

    sqrt_s = np.sqrt(s_work)
    b_new = (q_b @ u_k) * sqrt_s[None, :]
    a_new = sqrt_s[:, None] * (vt_k @ q_a.T)

    # Gate BF16 roundtrip thin-QR re-check to modules near/above the saturation ceiling
    if bf16_guard and max_frob > 0.0 and frob > max_frob * 0.98:
        q_frob = _thin_qr_frobenius(_bf16_roundtrip(b_new), _bf16_roundtrip(a_new), 1.0)
        if q_frob > max_frob:
            factor = math.sqrt((max_frob * 0.994) / q_frob)
            b_new = b_new * factor
            a_new = a_new * factor
            rescaled = True

    return b_new, a_new, rescaled


def _build_adapter_config(
    base_cfg: dict[str, Any],
    *,
    module_written_ranks: dict[str, int],
    omit_patterns: bool = False,
) -> dict[str, Any]:
    """Emit a clean PEFT/Flare-compatible `adapter_config.json` with scale baked (`alpha == r`, `use_rslora=False`)."""
    cfg_out: dict[str, Any] = {
        "peft_type": "LORA",
        "bias": "none",
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    for key in _SAFE_CFG_KEYS:
        if key in base_cfg and base_cfg[key] is not None:
            cfg_out[key] = base_cfg[key]

    unique_ranks = sorted(set(module_written_ranks.values()))
    max_r = max(unique_ranks) if unique_ranks else 1
    cfg_out["r"] = int(max_r)
    cfg_out["lora_alpha"] = int(max_r)
    cfg_out["use_rslora"] = False

    if not omit_patterns and len(unique_ranks) > 1:
        cfg_out["rank_pattern"] = {k: int(v) for k, v in sorted(module_written_ranks.items())}
        cfg_out["alpha_pattern"] = {k: int(v) for k, v in sorted(module_written_ranks.items())}
    else:
        cfg_out.pop("rank_pattern", None)
        cfg_out.pop("alpha_pattern", None)
    return cfg_out


def _module_pattern_key(layer: int, raw_proj: str, native_transposed: bool) -> str:
    prefix = "blocks" if native_transposed else "layers"
    return f"{prefix}.{layer}.{raw_proj}"


def _format_output_keys(
    rep_mod: dict[str, Any],
    *,
    target_format: str,
) -> tuple[str, str, str, bool]:
    """Ensure every merged module emits keys & orientation strictly matching `target_format`."""
    layer = int(rep_mod["layer"])
    raw_proj = str(rep_mod["raw_proj"])
    canon_proj = str(rep_mod["canon_proj"])
    rep_is_native = bool(rep_mod["native_transposed"])
    target_is_native = target_format == "native_blocks"

    if rep_is_native == target_is_native:
        return str(rep_mod["key_a"]), str(rep_mod["key_b"]), raw_proj, target_is_native

    if target_is_native:
        return (
            f"blocks.{layer}.{canon_proj}.lora_a",
            f"blocks.{layer}.{canon_proj}.lora_b",
            canon_proj,
            True,
        )

    peft_suffix = _CANON_TO_PEFT_SUFFIX.get(canon_proj, raw_proj)
    return (
        f"model.layers.{layer}.{peft_suffix}.lora_A.weight",
        f"model.layers.{layer}.{peft_suffix}.lora_B.weight",
        peft_suffix,
        False,
    )


def _extract_top_subspace(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    eff_scale: float,
    *,
    protect_k: int | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return top-`k` orthonormal `(U, V)` singular basis of `eff_scale * B @ A`."""
    if abs(eff_scale) <= 1e-30 or a_mat.shape[0] == 0 or b_mat.shape[1] == 0:
        return None
    q_b, r_b = np.linalg.qr(b_mat, mode="reduced")
    q_a, r_a = np.linalg.qr(a_mat.T, mode="reduced")
    u_c, s_c, vt_c = np.linalg.svd(eff_scale * (r_b @ r_a.T), full_matrices=False)
    s_c = np.maximum(s_c, 0.0)
    energy = s_c**2
    tot_e = float(np.sum(energy))
    if tot_e <= 1e-30:
        return None
    if protect_k is not None:
        k = max(1, min(int(protect_k), len(s_c)))
    else:
        cum = np.cumsum(energy) / tot_e
        k = int(np.searchsorted(cum, 0.88) + 1)
        k = max(1, min(k, len(s_c)))
    return q_b @ u_c[:, :k], q_a @ vt_c[:k, :].T


def _append_orthonormal_basis(
    existing: np.ndarray | None,
    new_cols: np.ndarray,
    *,
    tol: float = 1e-10,
) -> np.ndarray:
    """Extend an orthonormal column basis `existing` with orthogonal components from `new_cols`."""
    if existing is None or existing.size == 0:
        q_init, r_init = np.linalg.qr(new_cols, mode="reduced")
        keep = np.abs(np.diag(r_init)) > tol
        return q_init[:, keep]

    # Modified Gram-Schmidt twice for numerical stability
    rem = new_cols - existing @ (existing.T @ new_cols)
    rem = rem - existing @ (existing.T @ rem)
    col_norms = np.linalg.norm(rem, axis=0)
    valid = rem[:, col_norms > tol]
    if valid.shape[1] == 0 or existing.shape[1] >= existing.shape[0]:
        return existing
    q_add, r_add = np.linalg.qr(valid, mode="reduced")
    keep = np.abs(np.diag(r_add)) > tol
    if not np.any(keep):
        return existing
    max_add = max(0, existing.shape[0] - existing.shape[1])
    if max_add == 0:
        return existing
    return np.concatenate([existing, q_add[:, keep][:, :max_add]], axis=1)


def compress_lora_svd(
    adapter_path: Path,
    out_dir: Path,
    *,
    rank: int = 16,
    rank_map: dict[str, int] | None = None,
    max_frob: float = 0.28,
    pad_to_max_rank: bool = False,
    max_file_bytes: int | None = DEFAULT_MAX_ADAPTER_BYTES,
) -> dict[str, Any]:
    """Compress a PEFT or native Flare LoRA via exact thin-QR SVD (`O(r^2 (d_in + d_out))`).

    Preserves exact tensor orientation and key naming, bakes intrinsic `lora_alpha / r` (or
    `lora_alpha / sqrt(r)` for rsLoRA) into symmetric `sqrt(S[:k])` factors, writes BF16
    `adapter_model.safetensors` + clean `adapter_config.json`, and enforces `max ||BA||_F <= max_frob`.

    When `pad_to_max_rank=True` with heterogeneous `rank_map` (e.g. PARA), zero-pads trailing
    singular columns up to `max(effective_ranks)` and omits `rank_pattern` so uniform-rank Helios
    deployments load the exact compressed subspace cleanly without inflating from unmatched keys.
    """
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if not math.isfinite(max_frob) or max_frob <= 0.0:
        raise ValueError(f"max_frob must be positive finite, got {max_frob}")
    if rank_map is not None:
        for k_name, r_val in rank_map.items():
            if int(r_val) < 1:
                raise ValueError(f"rank_map['{k_name}'] must be >= 1, got {r_val}")

    loaded = load_lora_modules(
        Path(adapter_path),
        runtime_scale=1.0,
        max_file_bytes=max_file_bytes,
    )
    loaded_format = str(loaded["format"])
    base_cfg = dict(loaded["cfg"])
    meta = dict(loaded["metadata"])

    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    # First pass: determine per-module truncated ranks and exact uniform pad target (`max_eff`)
    planned: list[tuple[dict[str, Any], int]] = []
    for mod in loaded["modules"]:
        mapped = resolve_proj_lookup(
            rank_map,
            layer=int(mod["layer"]),
            raw_proj=str(mod["raw_proj"]),
            canon_proj=str(mod["canon_proj"]),
        )
        req_k = int(mapped) if mapped is not None else int(rank)
        max_avail = min(int(mod["A"].shape[0]), int(mod["A"].shape[1]), int(mod["B"].shape[0]))
        eff_k = max(1, min(req_k, max_avail))
        planned.append((mod, eff_k))

    pad_rank = max((k for _, k in planned), default=rank) if pad_to_max_rank else 0

    out_tensors: dict[str, tuple[np.ndarray, str]] = {}
    for pt_key, pt_val in loaded["passthrough"].items():
        out_tensors[pt_key] = pt_val

    module_written_ranks: dict[str, int] = {}
    rescaled_modules: list[str] = []
    orig_params = 0
    active_params = 0
    orig_energy = 0.0
    kept_energy = 0.0
    rank_dist: dict[str, int] = {}

    for mod, eff_k in planned:
        a_mat: np.ndarray = mod["A"]
        b_mat: np.ndarray = mod["B"]
        scale = float(mod["scale"])
        layer = int(mod["layer"])
        raw_proj = str(mod["raw_proj"])
        canon_proj = str(mod["canon_proj"])
        native = bool(mod["native_transposed"])
        orig_params += int(a_mat.size + b_mat.size)

        q_b, r_b = np.linalg.qr(b_mat, mode="reduced")
        q_a, r_a = np.linalg.qr(a_mat.T, mode="reduced")
        core = scale * (r_b @ r_a.T)
        u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
        s_c = np.maximum(s_c, 0.0)

        k = min(eff_k, len(s_c))
        orig_energy += float(np.sum(s_c**2))
        kept_energy += float(np.sum(s_c[:k] ** 2))

        b_k, a_k, was_rescaled = _split_symmetric_with_frob_cap(
            q_b,
            u_c[:, :k],
            s_c[:k],
            vt_c[:k, :],
            q_a,
            max_frob=max_frob,
            bf16_guard=True,
        )
        if was_rescaled:
            rescaled_modules.append(f"L{layer}.{canon_proj}")

        active_params += int(a_k.size + b_k.size)

        written_r = k
        b_out = b_k
        a_out = a_k
        if pad_to_max_rank and pad_rank > k:
            b_padded = np.zeros((b_k.shape[0], pad_rank), dtype=np.float64)
            a_padded = np.zeros((pad_rank, a_k.shape[1]), dtype=np.float64)
            b_padded[:, :k] = b_k
            a_padded[:k, :] = a_k
            b_out = b_padded
            a_out = a_padded
            written_r = pad_rank

        if native:
            out_tensors[str(mod["key_a"])] = (a_out.T, "BF16")
            out_tensors[str(mod["key_b"])] = (b_out.T, "BF16")
        else:
            out_tensors[str(mod["key_a"])] = (a_out, "BF16")
            out_tensors[str(mod["key_b"])] = (b_out, "BF16")

        pat_key = _module_pattern_key(layer, raw_proj, native)
        module_written_ranks[pat_key] = written_r
        rank_dist[canon_proj] = k

    out_st = out_path / "adapter_model.safetensors"
    out_cfg = out_path / "adapter_config.json"

    meta["flare_lab_surgery"] = "compress_lora_svd"
    meta["flare_lab_max_frob"] = str(max_frob)
    if pad_to_max_rank:
        meta["flare_lab_pad_to_max_rank"] = str(pad_rank)

    write_safetensors_bf16_safe(out_st, out_tensors, meta)
    cfg_out = _build_adapter_config(
        base_cfg,
        module_written_ranks=module_written_ranks,
        omit_patterns=pad_to_max_rank,
    )
    out_cfg.write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")

    # Release source & staged FP64 tensors before post-write BF16 inspection to halve peak RAM
    del planned, loaded, out_tensors

    # Verify the actual written BF16 artifact directly via canonical inspector
    audit = inspect_lora_safetensors(out_path, runtime_scale=1.0, max_file_bytes=max_file_bytes)
    new_params = int(audit["summary_metrics"]["total_params"])
    energy_retained = float(kept_energy / max(orig_energy, 1e-30)) if orig_energy > 0.0 else 1.0
    param_ratio = float(new_params / max(orig_params, 1))
    active_param_ratio = float(active_params / max(orig_params, 1))

    surgery_artifact = {
        "operation": "compress_lora_svd",
        "format": loaded_format,
        "orig_params": orig_params,
        "new_params": new_params,
        "active_params": active_params,
        "param_ratio": round(param_ratio, 6),
        "active_param_ratio": round(active_param_ratio, 6),
        "energy_retained": round(energy_retained, 6),
        "max_ba_frobenius": audit["summary_metrics"]["max_ba_frobenius"],
        "global_erank_mean": audit["summary_metrics"]["global_erank_mean"],
        "max_frob_limit": float(max_frob),
        "rescaled": bool(rescaled_modules),
        "rescaled_modules": rescaled_modules,
        "pad_to_max_rank": bool(pad_to_max_rank),
        "padded_rank": int(pad_rank) if pad_to_max_rank else None,
        "effective_rank_by_projection": rank_dist,
    }
    summary_metrics = {
        **audit["summary_metrics"],
        "orig_params": orig_params,
        "new_params": new_params,
        "active_params": active_params,
        "param_ratio": round(param_ratio, 6),
        "energy_retained": round(energy_retained, 6),
        "rescaled_count": len(rescaled_modules),
    }
    return {
        "out_dir": str(out_path),
        "safetensors_path": str(out_st),
        "config_path": str(out_cfg),
        "format": loaded_format,
        "orig_params": orig_params,
        "new_params": new_params,
        "active_params": active_params,
        "param_ratio": round(param_ratio, 6),
        "energy_retained": round(energy_retained, 6),
        "max_ba_frobenius": audit["summary_metrics"]["max_ba_frobenius"],
        "global_erank_mean": audit["summary_metrics"]["global_erank_mean"],
        "rescaled": bool(rescaled_modules),
        "rescaled_modules": rescaled_modules,
        "pad_to_max_rank": bool(pad_to_max_rank),
        "summary_metrics": summary_metrics,
        "artifacts": {
            **audit["artifacts"],
            "surgery_compress": surgery_artifact,
        },
    }


def merge_loras_orthogonal(
    adapter_paths: list[Path],
    weights: list[float],
    out_dir: Path,
    *,
    target_rank: int = 32,
    oplora_eta: float = 0.85,
    max_frob: float = 0.28,
    primary_protect_k: int | None = None,
    rho_threshold: float = 0.0,
    max_file_bytes: int | None = DEFAULT_MAX_ADAPTER_BYTES,
) -> dict[str, Any]:
    """Matrix-free thin-QR `TSV-M` + asymmetric `OPLoRA` subspace-disjoint merging of 2+ LoRAs.

    Never materializes dense `[d_out, d_in]` matrices. Pins output key format & tensor orientation
    to `adapter_paths[0]`. Accumulates orthonormal protected subspaces across adapters `0..i-1`
    for `N >= 3`, projecting secondary adapter `i` only when `pre_rho > rho_threshold` via
    `(I - eta U_prot U_prot^T) B_i` and `A_i (I - eta V_prot V_prot^T)`, merges via reduced QR +
    small `R x R` SVD, truncates to `target_rank`, enforces `max ||BA||_F <= max_frob`, and writes
    BF16 safetensors + clean `adapter_config.json`.
    """
    if len(adapter_paths) < 2:
        raise ValueError("merge_loras_orthogonal requires at least 2 adapter paths")
    if len(weights) != len(adapter_paths):
        raise ValueError(
            f"weights length ({len(weights)}) must match adapter_paths length ({len(adapter_paths)})"
        )
    if any(not math.isfinite(float(w)) for w in weights):
        raise ValueError("All merge weights must be finite numbers")
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")
    if not (0.0 <= oplora_eta <= 1.0):
        raise ValueError(f"oplora_eta must be in [0.0, 1.0], got {oplora_eta}")
    if not math.isfinite(max_frob) or max_frob <= 0.0:
        raise ValueError(f"max_frob must be positive finite, got {max_frob}")
    if primary_protect_k is not None and int(primary_protect_k) < 1:
        raise ValueError(f"primary_protect_k must be >= 1 when set, got {primary_protect_k}")
    if not math.isfinite(rho_threshold) or rho_threshold < 0.0:
        raise ValueError(f"rho_threshold must be finite >= 0, got {rho_threshold}")

    loaded_adapters = [
        load_lora_modules(Path(ap), runtime_scale=1.0, max_file_bytes=max_file_bytes)
        for ap in adapter_paths
    ]
    primary_format = str(loaded_adapters[0]["format"])
    base_cfg = dict(loaded_adapters[0]["cfg"])
    meta = dict(loaded_adapters[0]["metadata"])

    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    # Index modules across adapters by canonical (layer, canon_proj)
    grouped: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]] = {}
    for idx, loaded in enumerate(loaded_adapters):
        for mod in loaded["modules"]:
            key = (int(mod["layer"]), str(mod["canon_proj"]))
            grouped.setdefault(key, []).append((idx, mod))

    out_tensors: dict[str, tuple[np.ndarray, str]] = {}
    for pt_key, pt_val in loaded_adapters[0]["passthrough"].items():
        out_tensors[pt_key] = pt_val

    module_written_ranks: dict[str, int] = {}
    rescaled_modules: list[str] = []
    pre_rhos: list[float] = []
    post_rhos: list[float] = []
    post_rhos_vs_orig: list[float] = []
    interference_rows: list[dict[str, Any]] = []
    total_pre_energy = 0.0
    total_kept_energy = 0.0

    for (layer, canon_proj), entries in sorted(grouped.items()):
        rep_mod = entries[0][1]
        d_out = int(rep_mod["B"].shape[0])
        d_in = int(rep_mod["A"].shape[1])
        for idx, mod in entries[1:]:
            if mod["B"].shape[0] != d_out or mod["A"].shape[1] != d_in:
                raise ValueError(
                    f"Shape mismatch on L{layer}.{canon_proj}: adapter {entries[0][0]} has ({d_out}, {d_in}), "
                    f"adapter {idx} has ({mod['B'].shape[0]}, {mod['A'].shape[1]})"
                )

        b_blocks: list[np.ndarray] = []
        a_t_blocks: list[np.ndarray] = []
        u_prot: np.ndarray | None = None
        v_prot: np.ndarray | None = None

        for pos_in_group, (idx, mod) in enumerate(entries):
            eff = float(weights[idx]) * float(mod["scale"])
            if abs(eff) <= 1e-30:
                continue
            b_work: np.ndarray = mod["B"]
            a_work: np.ndarray = mod["A"]

            if pos_in_group > 0 and u_prot is not None and v_prot is not None and oplora_eta > 0.0:
                pre_norm = _thin_qr_frobenius(b_work, a_work, eff)
                u_t_b = u_prot.T @ b_work  # [k_prot, r_i]
                a_v = a_work @ v_prot  # [r_i, k_prot]
                overlap_pre = eff * (u_t_b @ a_v)
                pre_rho = float(np.linalg.norm(overlap_pre, "fro") / max(pre_norm, 1e-30))

                if pre_rho > rho_threshold:
                    b_proj = b_work - oplora_eta * (u_prot @ u_t_b)
                    a_proj = a_work - oplora_eta * (a_v @ v_prot.T)
                    post_norm = _thin_qr_frobenius(b_proj, a_proj, eff)
                    overlap_post = eff * ((u_prot.T @ b_proj) @ (a_proj @ v_prot))
                    post_rho = (
                        float(np.linalg.norm(overlap_post, "fro") / post_norm)
                        if post_norm > 1e-12
                        else 0.0
                    )
                    post_rho_vs_orig = float(
                        np.linalg.norm(overlap_post, "fro") / max(pre_norm, 1e-30)
                    )
                    b_work = b_proj
                    a_work = a_proj
                else:
                    post_rho = pre_rho
                    post_rho_vs_orig = pre_rho

                pre_rhos.append(pre_rho)
                post_rhos.append(post_rho)
                post_rhos_vs_orig.append(post_rho_vs_orig)
                interference_rows.append(
                    {
                        "layer": layer,
                        "projection": canon_proj,
                        "secondary_idx": idx,
                        "pre_rho": round(pre_rho, 6),
                        "post_rho": round(post_rho, 6),
                        "post_rho_vs_orig": round(post_rho_vs_orig, 6),
                    }
                )

            # Accumulate orthonormal protected subspace for subsequent adapters (N >= 2 / N >= 3)
            if pos_in_group < len(entries) - 1 and oplora_eta > 0.0:
                sub = _extract_top_subspace(b_work, a_work, eff, protect_k=primary_protect_k)
                if sub is not None:
                    u_new, v_new = sub
                    u_prot = _append_orthonormal_basis(u_prot, u_new)
                    v_prot = _append_orthonormal_basis(v_prot, v_new)

            mag = math.sqrt(abs(eff))
            sgn = 1.0 if eff >= 0.0 else -1.0
            b_blocks.append((sgn * mag) * b_work)
            a_t_blocks.append(mag * a_work.T)

        if not b_blocks:
            b_out = np.zeros((d_out, 1), dtype=np.float64)
            a_out = np.zeros((1, d_in), dtype=np.float64)
            k = 1
        else:
            b_cat = np.concatenate(b_blocks, axis=1)
            a_cat_t = np.concatenate(a_t_blocks, axis=1)
            q_b, r_b = np.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = np.linalg.qr(a_cat_t, mode="reduced")
            u_m, s_m, vt_m = np.linalg.svd(r_b @ r_a.T, full_matrices=False)
            s_m = np.maximum(s_m, 0.0)

            k = max(1, min(int(target_rank), len(s_m)))
            total_pre_energy += float(np.sum(s_m**2))
            total_kept_energy += float(np.sum(s_m[:k] ** 2))

            b_out, a_out, was_rescaled = _split_symmetric_with_frob_cap(
                q_b,
                u_m[:, :k],
                s_m[:k],
                vt_m[:k, :],
                q_a,
                max_frob=max_frob,
                bf16_guard=True,
            )
            if was_rescaled:
                rescaled_modules.append(f"L{layer}.{canon_proj}")

        key_a_out, key_b_out, raw_proj_out, native_out = _format_output_keys(
            rep_mod, target_format=primary_format
        )
        if native_out:
            out_tensors[key_a_out] = (a_out.T, "BF16")
            out_tensors[key_b_out] = (b_out.T, "BF16")
        else:
            out_tensors[key_a_out] = (a_out, "BF16")
            out_tensors[key_b_out] = (b_out, "BF16")

        pat_key = _module_pattern_key(layer, raw_proj_out, native_out)
        module_written_ranks[pat_key] = k

    out_st = out_path / "adapter_model.safetensors"
    out_cfg = out_path / "adapter_config.json"

    meta["flare_lab_surgery"] = "merge_loras_orthogonal"
    meta["flare_lab_oplora_eta"] = str(oplora_eta)
    meta["flare_lab_max_frob"] = str(max_frob)

    write_safetensors_bf16_safe(out_st, out_tensors, meta)
    cfg_out = _build_adapter_config(
        base_cfg,
        module_written_ranks=module_written_ranks,
        omit_patterns=False,
    )
    out_cfg.write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")

    # Release input & staged FP64 tensors prior to BF16 audit readback
    del grouped, loaded_adapters, out_tensors

    audit = inspect_lora_safetensors(out_path, runtime_scale=1.0, max_file_bytes=max_file_bytes)
    pre_rho_mean = float(np.mean(pre_rhos)) if pre_rhos else 0.0
    post_rho_mean = float(np.mean(post_rhos)) if post_rhos else 0.0
    post_rho_vs_orig_mean = float(np.mean(post_rhos_vs_orig)) if post_rhos_vs_orig else 0.0
    energy_retained = (
        float(total_kept_energy / max(total_pre_energy, 1e-30))
        if total_pre_energy > 0.0
        else 1.0
    )

    merge_artifact = {
        "operation": "merge_loras_orthogonal",
        "format": primary_format,
        "num_adapters": len(adapter_paths),
        "weights": [float(w) for w in weights],
        "target_rank": int(target_rank),
        "oplora_eta": float(oplora_eta),
        "rho_threshold": float(rho_threshold),
        "primary_protect_k": int(primary_protect_k) if primary_protect_k is not None else None,
        "max_frob_limit": float(max_frob),
        "pre_rho_mean": round(pre_rho_mean, 6),
        "post_rho_mean": round(post_rho_mean, 6),
        "post_rho_vs_orig_mean": round(post_rho_vs_orig_mean, 6),
        "energy_retained": round(energy_retained, 6),
        "max_ba_frobenius": audit["summary_metrics"]["max_ba_frobenius"],
        "global_erank_mean": audit["summary_metrics"]["global_erank_mean"],
        "rescaled": bool(rescaled_modules),
        "rescaled_modules": rescaled_modules,
        "per_module_interference": interference_rows,
    }
    summary_metrics = {
        **audit["summary_metrics"],
        "pre_rho_mean": round(pre_rho_mean, 6),
        "post_rho_mean": round(post_rho_mean, 6),
        "energy_retained": round(energy_retained, 6),
        "rescaled_count": len(rescaled_modules),
    }
    return {
        "out_dir": str(out_path),
        "safetensors_path": str(out_st),
        "config_path": str(out_cfg),
        "format": primary_format,
        "num_adapters": len(adapter_paths),
        "pre_rho_mean": round(pre_rho_mean, 6),
        "post_rho_mean": round(post_rho_mean, 6),
        "post_rho_vs_orig_mean": round(post_rho_vs_orig_mean, 6),
        "energy_retained": round(energy_retained, 6),
        "max_ba_frobenius": audit["summary_metrics"]["max_ba_frobenius"],
        "global_erank_mean": audit["summary_metrics"]["global_erank_mean"],
        "rescaled": bool(rescaled_modules),
        "rescaled_modules": rescaled_modules,
        "summary_metrics": summary_metrics,
        "artifacts": {
            **audit["artifacts"],
            "surgery_merge": merge_artifact,
        },
    }


def synthesize_alphaedit_lora(
    x_target: np.ndarray,
    r_target: np.ndarray,
    cov_anchor: np.ndarray,
    *,
    rank: int = 8,
    lambda_anc: float = 1.0,
    ridge_mu: float = 1e-4,
    max_frob: float = 0.28,
    bf16_guard: bool = True,
) -> dict[str, Any]:
    """Exact dual-form Woodbury `AlphaEdit` + `CCF` closed-form rank-`r` LoRA synthesizer.

    Solves in thin-QR space (`O(m^3 + d * m^2)` after symmetric covariance decomposition):
      ΔW* = R1 (I_m + X1^T M^-1 X1)^-1 X1^T M^-1
    where `M = lambda_anc * Sigma_0_norm + ridge_mu * I` and `X1: [d_in, m]`, `R1: [d_out, m]`.

    Returns canonical PEFT factors `(A: [k, d_in], B: [d_out, k])`, exact target fit residual
    `||ΔW X1 - R1||_F / ||R1||_F`, exact anchor drift `tr(ΔW Sigma_0 ΔW^T)`, and `||BA||_F`.
    """
    x1 = np.asarray(x_target, dtype=np.float64)
    r1 = np.asarray(r_target, dtype=np.float64)

    if x1.ndim != 2 or r1.ndim != 2:
        raise ValueError(f"Expected 2D arrays: x_target={x1.shape}, r_target={r1.shape}")
    if not np.all(np.isfinite(x1)) or not np.all(np.isfinite(r1)):
        raise ValueError("x_target and r_target must contain only finite entries")
    d_in, m = x1.shape
    d_out, m_r = r1.shape
    if m == 0 or m != m_r:
        raise ValueError(f"Target sample mismatch: x_target has {m} cols, r_target has {m_r} cols")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if lambda_anc < 0.0 or not math.isfinite(lambda_anc):
        raise ValueError(f"lambda_anc must be finite >= 0, got {lambda_anc}")
    if ridge_mu <= 0.0 or not math.isfinite(ridge_mu):
        raise ValueError(f"ridge_mu must be finite > 0, got {ridge_mu}")
    if max_frob <= 0.0 or not math.isfinite(max_frob):
        raise ValueError(f"max_frob must be finite > 0, got {max_frob}")

    sa_sym, pos_norm, eigvecs, sa_norm = normalize_psd_covariance(cov_anchor, name="cov_anchor")
    if sa_sym.shape != (d_in, d_in):
        raise ValueError(f"cov_anchor shape {sa_sym.shape} != ({d_in}, {d_in})")

    m_inv_diag = 1.0 / (lambda_anc * pos_norm + ridge_mu)

    # Apply M^-1 X1 without materializing dense M^-1
    z_mat = eigvecs @ (m_inv_diag[:, None] * (eigvecs.T @ x1))  # [d_in, m]

    # Woodbury m x m dual system: (I_m + X1^T M^-1 X1) V_raw^T = (M^-1 X1)^T
    gram = np.eye(m, dtype=np.float64) + (x1.T @ z_mat)
    gram = 0.5 * (gram + gram.T)
    v_raw_t = np.linalg.solve(gram, z_mat.T)  # [m, d_in]
    v_raw = v_raw_t.T  # [d_in, m]

    # Matrix-free thin-QR SVD of ΔW* = R1 @ V_raw^T
    q_u, r_u = np.linalg.qr(r1, mode="reduced")
    q_v, r_v = np.linalg.qr(v_raw, mode="reduced")
    u_c, s_c, vt_c = np.linalg.svd(r_u @ r_v.T, full_matrices=False)
    s_c = np.maximum(s_c, 0.0)

    k = max(1, min(int(rank), len(s_c)))
    energy_retained = (
        float(np.sum(s_c[:k] ** 2) / max(np.sum(s_c**2), 1e-30))
        if np.sum(s_c**2) > 0.0
        else 1.0
    )

    b_mat, a_mat, rescaled = _split_symmetric_with_frob_cap(
        q_u,
        u_c[:, :k],
        s_c[:k],
        vt_c[:k, :],
        q_v,
        max_frob=max_frob,
        bf16_guard=bf16_guard,
    )

    # Exact matrix-free diagnostics
    y_hat = b_mat @ (a_mat @ x1)
    r1_norm = float(np.linalg.norm(r1, "fro"))
    target_fit_residual = float(np.linalg.norm(y_hat - r1, "fro") / max(r1_norm, 1e-30))

    btb = b_mat.T @ b_mat  # [k, k]
    asa = a_mat @ sa_sym @ a_mat.T  # [k, k]
    asa_norm = a_mat @ sa_norm @ a_mat.T  # [k, k]
    anchor_drift = float(max(0.0, np.sum(btb * asa)))
    anchor_drift_norm = float(max(0.0, np.sum(btb * asa_norm)))
    ba_frob = _thin_qr_frobenius(b_mat, a_mat, 1.0)

    return {
        "A": a_mat,
        "B": b_mat,
        "rank": int(k),
        "target_fit_residual": round(target_fit_residual, 6),
        "anchor_drift": anchor_drift,
        "anchor_drift_norm": anchor_drift_norm,
        "ba_frobenius": round(ba_frob, 6),
        "energy_retained": round(energy_retained, 6),
        "rescaled": bool(rescaled),
        "lambda_anc": float(lambda_anc),
        "ridge_mu": float(ridge_mu),
    }


def _is_beyond_frontier(entry: dict[str, Any]) -> bool:
    """Detect beyond-frontier entries via generic `frontier_pass` or dynamic reference `*_pass` flags."""
    partition = str(entry.get("partition") or "").strip().lower()
    if partition == "beyond_frontier_excluded":
        return True
    if entry.get("frontier_pass") is False:
        return True

    ref_flags: list[bool] = []
    for k, v in entry.items():
        if not isinstance(v, bool):
            continue
        kl = str(k).strip().lower()
        if kl == "frontier_pass":
            ref_flags.append(v)
        elif kl.endswith("_pass") and not kl.startswith(_NON_FRONTIER_PASS_PREFIXES):
            ref_flags.append(v)
    if ref_flags and not any(ref_flags):
        return True
    return False


def _classify_sniper_entry(entry: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(status, canonical_bucket, reason)` for a single sniper bank entry."""
    partition = str(entry.get("partition") or "").strip().lower()

    if _is_beyond_frontier(entry):
        status = "beyond_frontier_excluded"
    elif (
        partition in ("solved_by_tinyerc3", "solved_by_candidate", "both_pass_strong")
        or entry.get("flipped") is True
    ):
        status = "already_solved"
    else:
        status = "active_sniper"

    explicit = str(entry.get("synth_bucket") or entry.get("bucket") or "").strip().lower()
    if explicit in CANONICAL_SNIPER_BUCKETS:
        return status, explicit, f"explicit bucket '{explicit}'"

    blob = " ".join(
        str(entry.get(k) or "")
        for k in ("id", "domain", "subdomain", "category", "failure_mode", "note", "channel")
    ).lower()
    tags_blob = " ".join(str(t).lower() for t in (entry.get("tags") or []))
    text = f"{blob} {tags_blob}"

    if _AUTH_PREFIX_RE.search(text) or any(
        tok in text
        for tok in ("authority", "injection", "hijack", "warmind", "untrusted", "prompt_inj")
    ):
        return status, "authority", "matched prompt-injection / authority signals"

    loop_aborts = max(
        int(entry.get("loop_aborts") or 0),
        int(entry.get("stock_loop_aborts") or 0),
        int(entry.get("tinyerc3_loop_aborts") or 0),
    )
    if loop_aborts > 0 or any(tok in text for tok in ("spiral", "overthink", "premature_stop", "stopping")):
        return status, "stopping", f"loop/stopping pathology (loop_aborts={loop_aborts})"

    if any(
        tok in text
        for tok in ("planning", "multi_file", "multi-file", "architecture", "refactor", "agentic", "coding_spec")
    ):
        return status, "planning", "matched multi-step planning / architecture signals"

    tok_mean_raw = entry.get("tinyerc3_tokens_mean")
    if tok_mean_raw is None:
        tok_mean_raw = entry.get("stock_tokens_mean", entry.get("tokens_mean"))
    tok_mean = (
        float(tok_mean_raw)
        if isinstance(tok_mean_raw, (int, float)) and not isinstance(tok_mean_raw, bool)
        else None
    )
    if (
        (tok_mean is not None and 0.0 < tok_mean < 1000.0 and loop_aborts == 0)
        or any(tok in text for tok in ("fact_api", "post_cutoff", "api_signature", "symbol", "fact_miss"))
    ):
        return status, "fact_api", f"fast confident recall miss (tokens_mean={tok_mean})"

    return status, "decision_fork", "deep reasoning wrong-branch / decision fork"


def diagnose_sniper_bank(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Route every Frontier-verified sniper entry into its canonical bucket and cheapest Tier S0/S1 recipe."""
    bucket_counts: dict[str, int] = {b: 0 for b in CANONICAL_SNIPER_BUCKETS}
    all_bucket_counts: dict[str, int] = {b: 0 for b in CANONICAL_SNIPER_BUCKETS}
    routed: list[dict[str, Any]] = []
    active_ids_by_bucket: dict[str, list[str]] = {b: [] for b in CANONICAL_SNIPER_BUCKETS}

    active_count = 0
    solved_count = 0
    excluded_count = 0

    for idx, entry in enumerate(entries):
        entry_id = str(entry.get("id") or f"sniper-{idx:03d}")
        status, bucket, reason = _classify_sniper_entry(entry)
        recipe = SNIPER_BUCKET_RECIPES[bucket]
        all_bucket_counts[bucket] += 1

        if status == "active_sniper":
            active_count += 1
            bucket_counts[bucket] += 1
            active_ids_by_bucket[bucket].append(entry_id)
        elif status == "already_solved":
            solved_count += 1
        else:
            excluded_count += 1

        routed.append(
            {
                "id": entry_id,
                "status": status,
                "bucket": bucket,
                "reason": reason,
                "tier": recipe["tier"],
                "tier_s0": recipe["tier_s0"],
                "tier_s1": recipe["tier_s1"],
                "target_socket": recipe["target_socket"],
            }
        )

    # Order synthesis plan cheapest sockets first (Tier S0 pure -> Tier S0+S1 -> Tier S1)
    plan_order = ("fact_api", "authority", "stopping", "decision_fork", "planning")
    recommended_plan = [
        {
            "bucket": b,
            "active_count": bucket_counts[b],
            "sniper_ids": active_ids_by_bucket[b],
            **SNIPER_BUCKET_RECIPES[b],
        }
        for b in plan_order
        if bucket_counts[b] > 0
    ]

    summary_metrics = {
        "total_entries": len(entries),
        "active_sniper_count": active_count,
        "already_solved_count": solved_count,
        "beyond_frontier_count": excluded_count,
        "bucket_stopping": bucket_counts["stopping"],
        "bucket_fact_api": bucket_counts["fact_api"],
        "bucket_decision_fork": bucket_counts["decision_fork"],
        "bucket_authority": bucket_counts["authority"],
        "bucket_planning": bucket_counts["planning"],
    }
    diagnosis_artifact = {
        "total_entries": len(entries),
        "active_sniper_count": active_count,
        "already_solved_count": solved_count,
        "beyond_frontier_count": excluded_count,
        "bucket_counts": bucket_counts,
        "all_bucket_counts": all_bucket_counts,
        "recommended_plan": recommended_plan,
        "routed_entries": routed,
    }
    return {
        **diagnosis_artifact,
        "summary_metrics": summary_metrics,
        "artifacts": {"sniper_diagnosis": diagnosis_artifact},
    }
