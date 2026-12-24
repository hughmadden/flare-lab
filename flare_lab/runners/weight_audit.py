"""Static LoRA spectral inspector (PEFT + native blocks.<L>) and safetensor drift audit."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from ..stats import lora_factor_svd

# Supports both HF PEFT keys and native Flare/blocks keys:
#   base_model.model.model.layers.30.self_attn.q_a_proj.lora_A.weight
#   model.layers.30.mlp.shared_experts.down_proj.lora_B.weight
#   blocks.30.wq_a.lora_a
PEFT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.default)?\.weight$"
)
NATIVE_RE = re.compile(
    r"(?:^|\.)blocks\.(\d+)\.(.+?)\.lora_([ab])$"
)

PROJ_ALIASES = {
    "self_attn.q_a_proj": "wq_a",
    "self_attn.q_b_proj": "wq_b",
    "self_attn.kv_a_proj_with_mqa": "wkv",
    "self_attn.kv_b_proj": "wkv_b",
    "self_attn.o_proj": "wo_b",
    "mlp.shared_experts.gate_proj": "shared.w1",
    "mlp.shared_experts.up_proj": "shared.w3",
    "mlp.shared_experts.down_proj": "shared.w2",
    "mlp.gate_proj": "w1",
    "mlp.up_proj": "w3",
    "mlp.down_proj": "w2",
}


def _canonical_proj(raw: str) -> str:
    return PROJ_ALIASES.get(raw, raw)


def _lookup_pattern(pattern_map: dict[str, Any], layer: int, raw_proj: str, canon_proj: str) -> float | None:
    if not isinstance(pattern_map, dict):
        return None
    candidates = [
        f"layers.{layer}.{raw_proj}",
        f"model.layers.{layer}.{raw_proj}",
        f"blocks.{layer}.{raw_proj}",
        f"blocks.{layer}.{canon_proj}",
        raw_proj,
        canon_proj,
    ]
    for key in candidates:
        if key in pattern_map:
            return float(pattern_map[key])
    for k, v in pattern_map.items():
        if f".{layer}." in k and (raw_proj in k or canon_proj in k):
            return float(v)
    return None


def _to_f64_2d(tensor: Any) -> np.ndarray:
    arr = np.asarray(tensor)
    if arr.dtype.kind == "V" or str(arr.dtype) == "bfloat16":
        # Manual BF16 -> FP32 bit shift when numpy receives raw uint16/bfloat16 views
        u16 = arr.view(np.uint16).astype(np.uint32)
        arr = (u16 << 16).view(np.float32)
    return arr.astype(np.float64)


def _load_tensor_f64(handle: Any, key: str) -> np.ndarray:
    """Load safetensors tensor robustly across FP32/FP16/BF16 without requiring PyTorch."""
    try:
        arr = handle.get_tensor(key)
        return _to_f64_2d(arr)
    except TypeError:
        # Pure-numpy safetensors backend raises TypeError on bfloat16; fallback via raw slice bytes
        raw_slice = handle.get_slice(key)
        shape = raw_slice.get_shape()
        dtype_str = str(raw_slice.get_dtype()).lower()
        if "bf16" in dtype_str or "bfloat16" in dtype_str:
            # Use PyTorch only if installed; otherwise read raw file buffer directly
            try:
                import torch  # type: ignore[import-not-found]

                with safe_open(handle._filename, framework="pt", device="cpu") as pt_f:  # type: ignore[attr-defined]
                    return pt_f.get_tensor(key).to(torch.float32).numpy().astype(np.float64)
            except ImportError as exc:
                raise RuntimeError(
                    f"BF16 tensor '{key}' (shape {shape}) requires torch or safetensors BF16 reader"
                ) from exc
        raise


def _read_safetensors_bf16_safe(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read all tensors from a safetensors file as float64 numpy arrays, supporting BF16 with zero Torch dependency."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file: {path}")
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_base = 8 + header_len
    metadata = {str(k): str(v) for k, v in (header.get("__metadata__") or {}).items()}

    tensors: dict[str, np.ndarray] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dtype = str(info["dtype"]).upper()
        shape = tuple(int(s) for s in info["shape"])
        start, end = info["data_offsets"]
        buf = memoryview(raw)[data_base + start : data_base + end]
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            tensors[key] = f32.astype(np.float64)
        elif dtype == "F16":
            tensors[key] = np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float64)
        elif dtype == "F32":
            tensors[key] = np.frombuffer(buf, dtype="<f4").reshape(shape).astype(np.float64)
        elif dtype == "F64":
            tensors[key] = np.frombuffer(buf, dtype="<f8").reshape(shape)
        else:
            # Fallback via safetensors library for any other supported dtype
            with safe_open(str(path), framework="numpy", device="cpu") as f:
                tensors[key] = _load_tensor_f64(f, key)
    return tensors, metadata


def inspect_lora_safetensors(
    adapter_path: Path,
    *,
    adapter_name: str | None = None,
    override_scale: float | None = None,
) -> dict[str, Any]:
    """Inspect a LoRA directory or `.safetensors` file and return complete SVD & saturation metrics."""
    p = adapter_path.expanduser().resolve()
    if p.is_dir():
        st_file = p / "adapter_model.safetensors"
        cfg_file = p / "adapter_config.json"
        if not st_file.exists():
            matches = sorted(p.glob("*.safetensors"))
            if not matches:
                raise FileNotFoundError(f"No .safetensors file found in {p}")
            st_file = matches[0]
    else:
        st_file = p
        cfg_file = p.parent / "adapter_config.json"

    if not st_file.is_file():
        raise FileNotFoundError(f"LoRA safetensors not found: {st_file}")

    cfg: dict[str, Any] = {}
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    tensors, _ = _read_safetensors_bf16_safe(st_file)
    digest = hashlib.blake2b(st_file.read_bytes(), digest_size=16).hexdigest()

    pairs: dict[tuple[int, str, str], dict[str, np.ndarray]] = {}
    detected_format = "peft"
    for key, arr in tensors.items():
        m_peft = PEFT_RE.search(key)
        if m_peft:
            layer = int(m_peft.group(1))
            raw_proj = m_peft.group(2)
            canon_proj = _canonical_proj(raw_proj)
            side = m_peft.group(3)  # 'A' or 'B'
            pairs.setdefault((layer, raw_proj, canon_proj), {})[side] = arr
            continue
        m_nat = NATIVE_RE.search(key)
        if m_nat:
            detected_format = "native_blocks"
            layer = int(m_nat.group(1))
            raw_proj = m_nat.group(2)
            canon_proj = _canonical_proj(raw_proj)
            side = "A" if m_nat.group(3) == "a" else "B"
            # Native blocks layout stores matmul orientation A:[in,r], B:[r,out] -> transpose to [r,in]/[out,r]
            pairs.setdefault((layer, raw_proj, canon_proj), {})[side] = arr.T

    if not pairs:
        raise ValueError(f"No LoRA A/B pairs recognized in {st_file} (keys sample: {list(tensors)[:4]})")

    default_r = float(cfg.get("r", cfg.get("rank", 0)) or 0)
    default_alpha = cfg.get("lora_alpha")
    direct_scale = cfg.get("lora_scale")
    alpha_pat = cfg.get("alpha_pattern") or {}
    rank_pat = cfg.get("rank_pattern") or {}

    modules: list[dict[str, Any]] = []
    all_sigmas: list[np.ndarray] = []
    total_params = 0
    layers_set: set[int] = set()
    projs_set: set[str] = set()

    for (layer, raw_proj, canon_proj), ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            continue
        a_mat = ab["A"]
        b_mat = ab["B"]
        r = int(a_mat.shape[0])
        total_params += int(a_mat.size + b_mat.size)

        if override_scale is not None:
            scale = float(override_scale)
            alpha = scale * r
        else:
            pat_a = _lookup_pattern(alpha_pat, layer, raw_proj, canon_proj)
            pat_r = _lookup_pattern(rank_pat, layer, raw_proj, canon_proj)
            eff_r = pat_r or default_r or float(r)
            if pat_a is not None:
                alpha = pat_a
                scale = alpha / max(eff_r, 1.0)
            elif default_alpha is not None:
                alpha = float(default_alpha)
                scale = alpha / max(eff_r, 1.0)
            elif direct_scale is not None:
                scale = float(direct_scale)
                alpha = scale * eff_r
            else:
                alpha = float(r)
                scale = 1.0

        svd = lora_factor_svd(a_mat, b_mat, scale=scale)
        layers_set.add(layer)
        projs_set.add(canon_proj)
        all_sigmas.append(np.asarray(svd["singular_values"], dtype=np.float64))
        modules.append(
            {
                "layer": layer,
                "projection": canon_proj,
                "rank": r,
                "alpha": round(float(alpha), 4),
                "scale": round(float(scale), 4),
                "frobenius_ba": round(float(svd["frobenius_ba"]), 6),
                "erank": round(float(svd["erank"]), 4),
                "cond_num": round(float(svd["cond_num"]), 3),
                "top1_sigma": round(float(svd["top1_sigma"]), 6),
                "effective_ratio": round(float(svd["effective_ratio"]), 4),
            }
        )

    layers = sorted(layers_set)
    projections = sorted(projs_set)
    layer_idx = {l: i for i, l in enumerate(layers)}
    proj_idx = {pr: i for i, pr in enumerate(projections)}

    norm_matrix: list[list[float | None]] = [[None for _ in projections] for _ in layers]
    erank_matrix: list[list[float | None]] = [[None for _ in projections] for _ in layers]
    for m in modules:
        li = layer_idx[m["layer"]]
        pi = proj_idx[m["projection"]]
        norm_matrix[li][pi] = m["frobenius_ba"]
        erank_matrix[li][pi] = m["erank"]

    # Mean singular value scree across modules padded to max rank
    max_r = max((len(s) for s in all_sigmas), default=0)
    scree: list[dict[str, Any]] = []
    if max_r > 0:
        padded = np.zeros((len(all_sigmas), max_r), dtype=np.float64)
        for i, s in enumerate(all_sigmas):
            padded[i, : len(s)] = s
        mean_s = padded.mean(axis=0)
        energies = mean_s**2
        tot_e = float(np.sum(energies)) or 1.0
        cum = np.cumsum(energies) / tot_e
        for idx in range(max_r):
            scree.append(
                {
                    "rank_idx": idx + 1,
                    "sigma": round(float(mean_s[idx]), 6),
                    "cum_energy": round(float(cum[idx]), 6),
                }
            )

    frob_vals = [m["frobenius_ba"] for m in modules]
    erank_vals = [m["erank"] for m in modules]
    global_frob = float(np.linalg.norm(frob_vals)) if frob_vals else 0.0
    max_ba = max(frob_vals) if frob_vals else 0.0
    mean_erank = float(np.mean(erank_vals)) if erank_vals else 0.0
    mean_eff_ratio = float(np.mean([m["effective_ratio"] for m in modules])) if modules else 0.0

    name = adapter_name or (p.name if p.is_dir() else p.stem)
    lora_svd_artifact = {
        "adapter_name": name,
        "adapter_digest": f"blake2b:{digest}",
        "format": detected_format,
        "total_params": total_params,
        "num_modules": len(modules),
        "global_frobenius_norm": round(global_frob, 6),
        "max_ba_frobenius": round(max_ba, 6),
        "mean_erank": round(mean_erank, 4),
        "mean_effective_ratio": round(mean_eff_ratio, 4),
        "saturation_threshold": 0.28,
        "layers": layers,
        "projections": projections,
        "norm_matrix": norm_matrix,
        "erank_matrix": erank_matrix,
        "scree": scree,
        "modules": modules,
    }
    summary_metrics = {
        "total_params": total_params,
        "num_modules": len(modules),
        "global_frobenius_norm": round(global_frob, 6),
        "max_ba_frobenius": round(max_ba, 6),
        "global_erank_mean": round(mean_erank, 4),
        "mean_effective_ratio": round(mean_eff_ratio, 4),
    }
    return {
        "adapter_name": name,
        "adapter_digest": f"blake2b:{digest}",
        "summary_metrics": summary_metrics,
        "artifacts": {"lora_svd": lora_svd_artifact},
    }
