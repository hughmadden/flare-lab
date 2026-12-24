"""Layer-wise activation drift, DSF++ Gram-Schmidt NXDirection, and CCF LoRA surgery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from safetensors.numpy import save_file

from ..client import FlareClient
from ..stats import contrastive_covariance_filter, gram_schmidt_orthogonalize
from .weight_audit import _read_safetensors_bf16_safe, PEFT_RE, NATIVE_RE


def run_layer_drift(
    client: FlareClient,
    *,
    baseline_arm: dict[str, Any],
    candidate_arm: dict[str, Any],
    anchor_prompts: list[str],
    target_prompts: list[str],
    layers: list[int] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Measure per-layer ||Δh||/||h||, cosine similarity, and RMS ratio for Anchor vs Target."""
    probe = client.probe()
    num_layers = int(probe.get("num_layers") or 40)
    layer_list = layers or list(range(num_layers))
    use_server_stats = bool(probe["capabilities"].get("layer_stats", False))

    if progress_cb:
        progress_cb(0.15, f"measuring anchor drift ({len(anchor_prompts)} prompts)")
    anchor_stats = _measure_prompt_group_drift(
        client,
        prompts=anchor_prompts,
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        layers=layer_list,
        use_server_stats=use_server_stats,
    )
    if progress_cb:
        progress_cb(0.60, f"measuring target drift ({len(target_prompts)} prompts)")
    target_stats = _measure_prompt_group_drift(
        client,
        prompts=target_prompts,
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        layers=layer_list,
        use_server_stats=use_server_stats,
    )

    artifact = {
        "layers": layer_list,
        "anchor_rel_l2": [round(float(v), 6) for v in anchor_stats["rel_l2"]],
        "target_rel_l2": [round(float(v), 6) for v in target_stats["rel_l2"]],
        "anchor_cosine": [round(float(v), 6) for v in anchor_stats["cosine"]],
        "target_cosine": [round(float(v), 6) for v in target_stats["cosine"]],
        "rms_ratio": [round(float(v), 6) for v in target_stats["rms_ratio"]],
    }
    summary = {
        "max_anchor_rel_l2": round(float(max(anchor_stats["rel_l2"], default=0.0)), 6),
        "max_target_rel_l2": round(float(max(target_stats["rel_l2"], default=0.0)), 6),
        "min_anchor_cosine": round(float(min(anchor_stats["cosine"], default=1.0)), 6),
        "min_target_cosine": round(float(min(target_stats["cosine"], default=1.0)), 6),
    }
    return {"summary_metrics": summary, "artifacts": {"layer_drift": artifact}}


def _measure_prompt_group_drift(
    client: FlareClient,
    *,
    prompts: list[str],
    baseline_arm: dict[str, Any],
    candidate_arm: dict[str, Any],
    layers: list[int],
    use_server_stats: bool,
) -> dict[str, list[float]]:
    n_layers = len(layers)
    if not prompts:
        return {
            "rel_l2": [0.0] * n_layers,
            "cosine": [1.0] * n_layers,
            "rms_ratio": [1.0] * n_layers,
        }

    token_lists = [client.tokenize(p, add_bos=True) for p in prompts]
    if use_server_stats:
        res = client.layer_stats(
            {
                "token_id_lists": token_lists,
                "layers": layers,
                **baseline_arm,
                "compare_arm": candidate_arm,
            }
        )
        cmp = res.get("comparison") or []
        by_layer = {int(r["layer"]): r for r in cmp}
        return {
            "rel_l2": [float(by_layer.get(l, {}).get("rel_l2_drift", 0.0)) for l in layers],
            "cosine": [float(by_layer.get(l, {}).get("cosine", 1.0)) for l in layers],
            "rms_ratio": [float(by_layer.get(l, {}).get("rms_ratio", 1.0)) for l in layers],
        }

    # Wave 1 fallback via /admin/observatory/extract (last-token residual vector per prompt)
    b_res = client.extract(
        {"token_id_lists": token_lists, "layers": layers, "pool": "last", **baseline_arm}
    )
    c_res = client.extract(
        {"token_id_lists": token_lists, "layers": layers, "pool": "last", **candidate_arm}
    )
    b_raw = b_res["vectors"] if "vectors" in b_res else b_res.get("activations")
    c_raw = c_res["vectors"] if "vectors" in c_res else c_res.get("activations")
    b_vecs = np.asarray(b_raw, dtype=np.float64)
    c_vecs = np.asarray(c_raw, dtype=np.float64)
    # Expected shape [N_prompts, N_layers, H] or [N_layers, H]
    if b_vecs.ndim == 2:
        b_vecs = b_vecs[None, :, :]
        c_vecs = c_vecs[None, :, :]

    rel_l2, cosine, rms_ratio = [], [], []
    for li in range(n_layers):
        bh = b_vecs[:, li, :]
        ch = c_vecs[:, li, :]
        diff_norm = np.linalg.norm(ch - bh, axis=-1)
        base_norm = np.linalg.norm(bh, axis=-1) + 1e-8
        cand_norm = np.linalg.norm(ch, axis=-1) + 1e-8
        cos = np.sum(bh * ch, axis=-1) / (base_norm * cand_norm)
        rel_l2.append(float(np.mean(diff_norm / base_norm)))
        cosine.append(float(np.mean(np.clip(cos, -1.0, 1.0))))
        rms_ratio.append(float(np.mean(cand_norm / base_norm)))
    return {"rel_l2": rel_l2, "cosine": cosine, "rms_ratio": rms_ratio}


def extract_nx_orthogonal_directions(
    exec_vectors_by_layer: dict[int, np.ndarray],
    refusal_vectors_by_layer: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Compute DSF++ Gram-Schmidt orthogonalized `v_exec^⊥(L)` against WARMIND `v_refusal(L)`."""
    layers = sorted(set(exec_vectors_by_layer) & set(refusal_vectors_by_layer))
    cos_list: list[float] = []
    exec_norms: list[float] = []
    retained_norms: list[float] = []
    ortho_vectors: dict[int, list[float]] = {}

    for layer in layers:
        res = gram_schmidt_orthogonalize(
            exec_vectors_by_layer[layer], refusal_vectors_by_layer[layer]
        )
        cos_list.append(round(float(res["cos_exec_refusal"]), 6))
        exec_norms.append(round(float(res["exec_norm"]), 6))
        retained_norms.append(round(float(res["ortho_retained_norm"]), 6))
        ortho_vectors[layer] = [float(x) for x in res["vector"]]  # type: ignore[union-attr]

    return {
        "ortho_vectors": ortho_vectors,
        "artifact": {
            "layers": layers,
            "cos_exec_refusal": cos_list,
            "exec_norm": exec_norms,
            "ortho_retained_norm": retained_norms,
        },
        "summary_metrics": {
            "nx_max_abs_cos_refusal": round(max((abs(c) for c in cos_list), default=0.0), 6),
            "nx_min_retained_norm": round(min(retained_norms, default=0.0), 6),
        },
    }


def _encode_bf16_safetensors(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str],
) -> None:
    """Write safetensors preserving exact original tensor dtypes (`BF16`/`F16`/`F32`/`F64`)."""
    import json

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        arr, dtype = tensors[key]
        if dtype == "BF16":
            f32 = np.ascontiguousarray(arr, dtype="<f4")
            u32 = f32.view("<u4")
            # Round-to-nearest-even FP32 -> BF16
            rounding = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
            u16 = ((u32 + rounding) >> 16).astype("<u2")
            raw = u16.tobytes()
            dt_str = "BF16"
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            dt_str = "F16"
        elif dtype == "F64":
            raw = np.ascontiguousarray(arr, dtype="<f8").tobytes()
            dt_str = "F64"
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            dt_str = "F32"
        header[key] = {
            "dtype": dt_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(len(hdr_bytes).to_bytes(8, "little"))
        fh.write(hdr_bytes)
        for chunk in chunks:
            fh.write(chunk)


def apply_ccf_lora_surgery(
    adapter_path: Path,
    output_path: Path,
    *,
    cov_anchor_by_layer: dict[int, np.ndarray],
    cov_target_by_layer: dict[int, np.ndarray] | None = None,
    lambda_reg: float = 0.5,
    preserve_norm: bool = True,
    max_file_bytes: int | None = None,
) -> dict[str, Any]:
    """Apply closed-form Contrastive Covariance Filtering (CCF) preserving original tensor dtypes."""
    tensors, metadata, orig_dtypes = _read_safetensors_bf16_safe(
        adapter_path, max_file_bytes=max_file_bytes
    )
    out_tensors: dict[str, tuple[np.ndarray, str]] = {}
    layers_filtered: set[int] = set()
    energies: list[float] = []
    anchor_ratios: list[float] = []

    for key, arr in tensors.items():
        orig_dt = orig_dtypes.get(key, "F32")
        m_peft = PEFT_RE.search(key)
        m_nat = NATIVE_RE.search(key) if not m_peft else None
        is_a = False
        layer = -1
        transpose_back = False
        if m_peft and m_peft.group(3) == "A":
            is_a = True
            layer = int(m_peft.group(1))
        elif m_nat and m_nat.group(3) == "a":
            is_a = True
            layer = int(m_nat.group(1))
            transpose_back = True

        if is_a and layer in cov_anchor_by_layer:
            a_work = arr.T if transpose_back else arr
            sa = cov_anchor_by_layer[layer]
            if a_work.shape[1] == sa.shape[0]:
                st = cov_target_by_layer.get(layer) if cov_target_by_layer else None
                res = contrastive_covariance_filter(
                    a_work, sa, st, lambda_reg=lambda_reg, preserve_norm=preserve_norm
                )
                a_filt = res["a_filtered"]
                out_arr = a_filt.T if transpose_back else a_filt  # type: ignore[union-attr]
                out_tensors[key] = (out_arr, orig_dt)
                layers_filtered.add(layer)
                energies.append(float(res["energy_retained"]))
                anchor_ratios.append(float(res["anchor_variance_ratio"]))
                continue

        out_tensors[key] = (arr, orig_dt)

    metadata["flare_lab_ccf_lambda"] = str(lambda_reg)
    _encode_bf16_safetensors(output_path, out_tensors, metadata)

    return {
        "output_path": str(output_path),
        "layers_filtered": sorted(layers_filtered),
        "mean_energy_retained": round(float(np.mean(energies)) if energies else 1.0, 6),
        "mean_anchor_variance_ratio": round(float(np.mean(anchor_ratios)) if anchor_ratios else 1.0, 6),
        "artifact": {
            "lambda_reg": lambda_reg,
            "before_anchor_kl": None,
            "after_anchor_kl": None,
            "before_target_delta_nll": None,
            "after_target_delta_nll": None,
            "energy_retained": round(float(np.mean(energies)) if energies else 1.0, 6),
            "anchor_variance_ratio": round(float(np.mean(anchor_ratios)) if anchor_ratios else 1.0, 6),
            "layers_filtered": sorted(layers_filtered),
        },
    }
