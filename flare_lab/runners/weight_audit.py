"""Static LoRA spectral inspector (PEFT + native blocks.<L>) and safetensor drift audit."""

from __future__ import annotations

import hashlib
import json
import mmap
import re
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from ..stats import lora_factor_svd

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB header safety cap
DEFAULT_MAX_ADAPTER_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB file size safety cap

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


def _stream_blake2b_hex(path: Path, *, max_bytes: int | None = None) -> str:
    h = hashlib.blake2b(digest_size=16)
    seen = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            seen += len(chunk)
            if max_bytes is not None and seen > max_bytes:
                raise ValueError(f"File exceeds size limit of {max_bytes} bytes")
            h.update(chunk)
    return h.hexdigest()


def _read_safetensors_bf16_safe(
    path: Path,
    *,
    max_file_bytes: int | None = DEFAULT_MAX_ADAPTER_BYTES,
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, str]]:
    """Read tensors via bounded mmap as float64 numpy arrays, supporting BF16 with zero Torch dependency.

    Returns `(tensors_f64, metadata, orig_dtypes)` where `orig_dtypes[k]` records `'BF16'|'F16'|'F32'|'F64'`.
    """
    st = path.stat()
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    file_size = st.st_size
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (too small): {path}")
    if max_file_bytes is not None and file_size > max_file_bytes:
        raise ValueError(
            f"Safetensors file ({file_size} bytes) exceeds limit ({max_file_bytes} bytes)"
        )

    tensors: dict[str, np.ndarray] = {}
    orig_dtypes: dict[str, str] = {}

    with path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        header_len = int.from_bytes(header_len_bytes, "little")
        if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} for size {file_size}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        data_len = file_size - data_base
        metadata = {str(k): str(v) for k, v in (header.get("__metadata__") or {}).items()}

        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for key, info in header.items():
                if key == "__metadata__":
                    continue
                dtype = str(info["dtype"]).upper()
                shape = tuple(int(s) for s in info["shape"])
                start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if start < 0 or end < start or end > data_len:
                    raise ValueError(f"Invalid tensor offsets [{start}, {end}] for '{key}'")
                orig_dtypes[key] = dtype
                tensors[key] = _decode_mmap_tensor(mm, data_base + start, end - start, dtype, shape, path, key)
    return tensors, metadata, orig_dtypes


def _decode_mmap_tensor(
    mm: mmap.mmap,
    offset: int,
    nbytes: int,
    dtype: str,
    shape: tuple[int, ...],
    path: Path,
    key: str,
) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(mm, dtype="<u2", count=nbytes // 2, offset=offset).reshape(shape)
        return ((u16.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
    if dtype == "F16":
        return np.frombuffer(mm, dtype="<f2", count=nbytes // 2, offset=offset).reshape(shape).astype(np.float64)
    if dtype == "F32":
        return np.frombuffer(mm, dtype="<f4", count=nbytes // 4, offset=offset).reshape(shape).astype(np.float64)
    if dtype == "F64":
        return np.frombuffer(mm, dtype="<f8", count=nbytes // 8, offset=offset).reshape(shape).copy()
    with safe_open(str(path), framework="numpy", device="cpu") as sf:
        return np.asarray(sf.get_tensor(key), dtype=np.float64)


def inspect_lora_safetensors(
    adapter_path: Path,
    *,
    adapter_name: str | None = None,
    runtime_scale: float = 1.0,
    override_scale: float | None = None,
    max_file_bytes: int | None = DEFAULT_MAX_ADAPTER_BYTES,
) -> dict[str, Any]:
    """Inspect a LoRA directory or `.safetensors` file and return complete SVD & saturation metrics.

    `runtime_scale` (default `1.0`) multiplies the intrinsic PEFT `lora_alpha / r` scale from
    `adapter_config.json`, matching Flare runtime `lora_scale` semantics.
    Use `override_scale` only to replace intrinsic PEFT scale completely.
    """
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

    tensors, _, _ = _read_safetensors_bf16_safe(st_file, max_file_bytes=max_file_bytes)
    digest = _stream_blake2b_hex(st_file, max_bytes=max_file_bytes)

    pairs: dict[tuple[int, str, str], dict[str, np.ndarray]] = {}
    detected_format = "peft"
    for key, arr in tensors.items():
        m_peft = PEFT_RE.search(key)
        if m_peft:
            layer = int(m_peft.group(1))
            raw_proj = m_peft.group(2)
            canon_proj = _canonical_proj(raw_proj)
            side = m_peft.group(3)
            pairs.setdefault((layer, raw_proj, canon_proj), {})[side] = arr
            continue
        m_nat = NATIVE_RE.search(key)
        if m_nat:
            detected_format = "native_blocks"
            layer = int(m_nat.group(1))
            raw_proj = m_nat.group(2)
            canon_proj = _canonical_proj(raw_proj)
            side = "A" if m_nat.group(3) == "a" else "B"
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
                peft_scale = alpha / max(eff_r, 1.0)
            elif default_alpha is not None:
                alpha = float(default_alpha)
                peft_scale = alpha / max(eff_r, 1.0)
            elif direct_scale is not None:
                peft_scale = float(direct_scale)
                alpha = peft_scale * eff_r
            else:
                alpha = float(r)
                peft_scale = 1.0
            scale = peft_scale * float(runtime_scale)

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
