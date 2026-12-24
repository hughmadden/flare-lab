"""Static LoRA spectral inspector (PEFT + native blocks.<L>) and safetensor drift audit."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import secrets
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from ..stats import lora_factor_svd

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB header safety cap
DEFAULT_MAX_ADAPTER_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB file size safety cap

PEFT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
NATIVE_RE = re.compile(
    r"(?:^|\.)blocks\.(\d+)\.(.+?)\.lora_([ab])$"
)
_LAYER_KEY_RE = re.compile(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.")

PROJ_ALIASES = {
    "attn.linears.wq_a": "wq_a",
    "attn.wq_a": "wq_a",
    "self_attn.q_a_proj": "wq_a",
    "attn.linears.wkv": "wkv",
    "attn.wkv": "wkv",
    "self_attn.kv_a_proj_with_mqa": "wkv",
    "self_attn.kv_b_proj": "wkv_b",
    "attn.linears.wq_b": "wq_b",
    "attn.wq_b": "wq_b",
    "self_attn.q_b_proj": "wq_b",
    "attn.linears.wo_a": "wo_a",
    "attn.wo_a": "wo_a",
    "self_attn.o_a_proj": "wo_a",
    "attn.linears.wo_b": "wo_b",
    "attn.wo_b": "wo_b",
    "self_attn.o_b_proj": "wo_b",
    "self_attn.o_proj": "wo_b",
    "ffn.shared_experts.w1": "shared.w1",
    "ffn.shared_experts.gate_proj": "shared.w1",
    "mlp.shared_experts.w1": "shared.w1",
    "mlp.shared_experts.gate_proj": "shared.w1",
    "shared_w1": "shared.w1",
    "ffn.shared_experts.w3": "shared.w3",
    "ffn.shared_experts.up_proj": "shared.w3",
    "mlp.shared_experts.w3": "shared.w3",
    "mlp.shared_experts.up_proj": "shared.w3",
    "shared_w3": "shared.w3",
    "ffn.shared_experts.w2": "shared.w2",
    "ffn.shared_experts.down_proj": "shared.w2",
    "mlp.shared_experts.w2": "shared.w2",
    "mlp.shared_experts.down_proj": "shared.w2",
    "shared_w2": "shared.w2",
    "mlp.gate_proj": "w1",
    "mlp.up_proj": "w3",
    "mlp.down_proj": "w2",
}


def _canonical_proj(raw: str) -> str:
    return PROJ_ALIASES.get(raw, raw)


def resolve_proj_lookup(
    mapping: dict[str, Any] | None,
    *,
    layer: int,
    raw_proj: str,
    canon_proj: str,
    full_key: str | None = None,
) -> Any:
    """Resolve a module- or projection-keyed mapping from most-specific to generic suffix."""
    if not isinstance(mapping, dict) or not mapping:
        return None
    canon_leaf = canon_proj.rsplit(".", 1)[-1]
    raw_leaf = raw_proj.rsplit(".", 1)[-1]
    candidates: list[str] = []
    if full_key:
        candidates.append(full_key)
    candidates.extend(
        [
            f"model.layers.{layer}.{raw_proj}",
            f"layers.{layer}.{raw_proj}",
            f"blocks.{layer}.{raw_proj}",
            f"blocks.{layer}.{canon_proj}",
            f"{layer}.{raw_proj}",
            f"{layer}.{canon_proj}",
            f"{layer}.{canon_leaf}",
            raw_proj,
            canon_proj,
            canon_leaf,
            raw_leaf,
        ]
    )
    for key in candidates:
        if key in mapping:
            return mapping[key]
    return None


def _lookup_pattern(pattern_map: dict[str, Any], layer: int, raw_proj: str, canon_proj: str) -> float | None:
    """Resolve PEFT/native `rank_pattern` or `alpha_pattern` via strict dot-boundary matching."""
    if not isinstance(pattern_map, dict) or not pattern_map:
        return None
    raw_leaf = raw_proj.rsplit(".", 1)[-1]
    canon_leaf = canon_proj.rsplit(".", 1)[-1]

    # 1. Exact layer-qualified or unscoped key lookup (highest priority)
    exact_candidates = [
        f"layers.{layer}.{raw_proj}",
        f"model.layers.{layer}.{raw_proj}",
        f"blocks.{layer}.{raw_proj}",
        f"blocks.{layer}.{canon_proj}",
        raw_proj,
        canon_proj,
        raw_leaf,
        canon_leaf,
    ]
    for key in exact_candidates:
        if key in pattern_map:
            return float(pattern_map[key])

    # 2. Strict dot-boundary suffix match for layer-qualified entries (e.g. base_model.model.layers.30.self_attn.o_proj)
    layered_suffixes = (
        f"layers.{layer}.{raw_proj}",
        f"blocks.{layer}.{raw_proj}",
        f"blocks.{layer}.{canon_proj}",
    )
    for pat in layered_suffixes:
        dot_pat = f".{pat}"
        for k, v in pattern_map.items():
            if k == pat or k.endswith(dot_pat):
                return float(v)

    # 3. Strict dot-boundary suffix match for unscoped projection/leaf patterns (never cross-layer!)
    unscoped_suffixes = (raw_proj, canon_proj, raw_leaf, canon_leaf)
    for pat in unscoped_suffixes:
        dot_pat = f".{pat}"
        for k, v in pattern_map.items():
            m_layer = _LAYER_KEY_RE.search(k)
            if m_layer is not None and int(m_layer.group(1)) != layer:
                continue
            if k == pat or k.endswith(dot_pat):
                return float(v)
    return None


def _encode_tensor_bytes(arr: np.ndarray, dtype_raw: str) -> tuple[bytes, str]:
    dtype = str(dtype_raw).upper()
    if dtype == "BF16":
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        u32 = f32.view("<u4")
        # IEEE-754 round-to-nearest-even FP32 -> BF16 with NaN quietening guard
        is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        rounding = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
        u16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
        if np.any(is_nan):
            u16 = np.where(is_nan, np.uint16(0x7FC0), u16)
        return u16.tobytes(), "BF16"
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes(), "F16"
    if dtype == "F64":
        return np.ascontiguousarray(arr, dtype="<f8").tobytes(), "F64"
    return np.ascontiguousarray(arr, dtype="<f4").tobytes(), "F32"


def _dtype_itemsize_and_code(dtype_raw: str) -> tuple[int, str]:
    dtype = str(dtype_raw).upper()
    if dtype == "BF16":
        return 2, "BF16"
    if dtype == "F16":
        return 2, "F16"
    if dtype == "F64":
        return 8, "F64"
    return 4, "F32"


def resolve_adapter_files(adapter_path: Path) -> tuple[Path, Path]:
    """Resolve a LoRA directory or `.safetensors` file to `(st_file, cfg_file)`."""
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
    return st_file, cfg_file


def write_safetensors_bf16_safe(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Stream-write safetensors with exact round-to-nearest-even BF16 support and zero Torch dependency."""
    sorted_keys = sorted(tensors)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    # Pass 1: compute exact header offsets without holding encoded byte copies in RAM
    offset = 0
    for key in sorted_keys:
        arr, dtype_raw = tensors[key]
        itemsize, dt_str = _dtype_itemsize_and_code(dtype_raw)
        nbytes = int(arr.size) * itemsize
        header[key] = {
            "dtype": dt_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    # Pass 2: stream-encode and write one tensor at a time atomically
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(len(hdr_bytes).to_bytes(8, "little"))
            fh.write(hdr_bytes)
            for key in sorted_keys:
                arr, dtype_raw = tensors[key]
                raw, _ = _encode_tensor_bytes(arr, dtype_raw)
                fh.write(raw)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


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


def load_lora_modules(
    adapter_path: Path,
    *,
    runtime_scale: float = 1.0,
    override_scale: float | None = None,
    max_file_bytes: int | None = DEFAULT_MAX_ADAPTER_BYTES,
) -> dict[str, Any]:
    """Load PEFT or native-blocks LoRA A/B factor pairs normalized to canonical `[r, d_in]` / `[d_out, r]`."""
    p = adapter_path.expanduser().resolve()
    st_file, cfg_file = resolve_adapter_files(p)

    cfg: dict[str, Any] = {}
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    tensors, metadata, orig_dtypes = _read_safetensors_bf16_safe(st_file, max_file_bytes=max_file_bytes)
    digest = _stream_blake2b_hex(st_file, max_bytes=max_file_bytes)

    pairs: dict[tuple[int, str, str], dict[str, Any]] = {}
    passthrough: dict[str, tuple[np.ndarray, str]] = {}
    detected_format = "peft"
    for key, arr in tensors.items():
        orig_dt = orig_dtypes.get(key, "F32")
        m_peft = PEFT_RE.search(key)
        if m_peft:
            layer = int(m_peft.group(1))
            raw_proj = m_peft.group(2)
            canon_proj = _canonical_proj(raw_proj)
            side = m_peft.group(3)
            entry = pairs.setdefault((layer, raw_proj, canon_proj), {"native_transposed": False})
            entry[side] = arr
            entry[f"key_{side}"] = key
            entry[f"dtype_{side}"] = orig_dt
            continue
        m_nat = NATIVE_RE.search(key)
        if m_nat:
            detected_format = "native_blocks"
            layer = int(m_nat.group(1))
            raw_proj = m_nat.group(2)
            canon_proj = _canonical_proj(raw_proj)
            side = "A" if m_nat.group(3) == "a" else "B"
            entry = pairs.setdefault((layer, raw_proj, canon_proj), {"native_transposed": True})
            entry[side] = arr.T
            entry[f"key_{side}"] = key
            entry[f"dtype_{side}"] = orig_dt
            continue
        passthrough[key] = (arr, orig_dt)

    if not pairs:
        raise ValueError(f"No LoRA A/B pairs recognized in {st_file} (keys sample: {list(tensors)[:4]})")

    default_r = float(cfg.get("r", cfg.get("rank", 0)) or 0)
    default_alpha = cfg.get("lora_alpha")
    direct_scale = cfg.get("lora_scale")
    use_rslora = bool(cfg.get("use_rslora", False))
    alpha_pat = cfg.get("alpha_pattern") or {}
    rank_pat = cfg.get("rank_pattern") or {}

    loaded_modules: list[dict[str, Any]] = []
    for (layer, raw_proj, canon_proj), ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            continue
        a_mat = np.asarray(ab["A"], dtype=np.float64)
        b_mat = np.asarray(ab["B"], dtype=np.float64)
        if a_mat.ndim != 2 or b_mat.ndim != 2 or a_mat.shape[0] != b_mat.shape[1]:
            raise ValueError(
                f"Invalid LoRA shapes on L{layer}.{canon_proj}: "
                f"A={a_mat.shape}, B={b_mat.shape} (expected 2D [r, d_in] & [d_out, r])"
            )
        r = int(a_mat.shape[0])

        if override_scale is not None:
            scale = float(override_scale)
            alpha = scale * (math.sqrt(max(r, 1.0)) if use_rslora else max(r, 1.0))
        else:
            pat_a = _lookup_pattern(alpha_pat, layer, raw_proj, canon_proj)
            pat_r = _lookup_pattern(rank_pat, layer, raw_proj, canon_proj)
            eff_r = pat_r or default_r or float(r)
            denom = math.sqrt(max(eff_r, 1.0)) if use_rslora else max(eff_r, 1.0)
            if pat_a is not None:
                alpha = pat_a
                peft_scale = alpha / denom
            elif default_alpha is not None:
                alpha = float(default_alpha)
                peft_scale = alpha / denom
            elif direct_scale is not None:
                peft_scale = float(direct_scale)
                alpha = peft_scale * denom
            else:
                alpha = float(r)
                peft_scale = 1.0
            scale = peft_scale * float(runtime_scale)

        loaded_modules.append(
            {
                "layer": layer,
                "raw_proj": raw_proj,
                "canon_proj": canon_proj,
                "key_a": str(ab["key_A"]),
                "key_b": str(ab["key_B"]),
                "dtype_a": str(ab["dtype_A"]),
                "dtype_b": str(ab["dtype_B"]),
                "native_transposed": bool(ab["native_transposed"]),
                "A": a_mat,
                "B": b_mat,
                "rank": r,
                "alpha": float(alpha),
                "scale": float(scale),
            }
        )

    if not loaded_modules:
        raise ValueError(f"No complete LoRA A/B pairs found in {st_file}")

    return {
        "adapter_path": p,
        "st_file": st_file,
        "cfg_file": cfg_file,
        "cfg": cfg,
        "metadata": metadata,
        "digest": digest,
        "format": detected_format,
        "modules": loaded_modules,
        "passthrough": passthrough,
    }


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
    loaded = load_lora_modules(
        adapter_path,
        runtime_scale=runtime_scale,
        override_scale=override_scale,
        max_file_bytes=max_file_bytes,
    )
    p: Path = loaded["adapter_path"]
    digest: str = loaded["digest"]
    detected_format: str = loaded["format"]

    modules: list[dict[str, Any]] = []
    all_sigmas: list[np.ndarray] = []
    total_params = 0
    layers_set: set[int] = set()
    projs_set: set[str] = set()

    for mod in loaded["modules"]:
        a_mat = mod["A"]
        b_mat = mod["B"]
        r = int(mod["rank"])
        layer = int(mod["layer"])
        canon_proj = str(mod["canon_proj"])
        alpha = float(mod["alpha"])
        scale = float(mod["scale"])
        total_params += int(a_mat.size + b_mat.size)

        svd = lora_factor_svd(a_mat, b_mat, scale=scale)
        layers_set.add(layer)
        projs_set.add(canon_proj)
        all_sigmas.append(np.asarray(svd["singular_values"], dtype=np.float64))
        modules.append(
            {
                "layer": layer,
                "projection": canon_proj,
                "rank": r,
                "alpha": round(alpha, 4),
                "scale": round(scale, 4),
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
