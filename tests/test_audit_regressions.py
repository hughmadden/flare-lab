"""Focused regression tests for every Wave 1 Gemini Carbon (High) audit finding (P0-1..P2-5)."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from flare_lab.client import FlareClient
from flare_lab.config import LabConfig, TargetConfig
from flare_lab.export.report_builder import export_report, scan_public_hygiene
from flare_lab.gates import evaluate_gates
from flare_lab.runners.layer_drift import _encode_bf16_safetensors, apply_ccf_lora_surgery
from flare_lab.runners.serving_bench import run_lora_scale_sweep
from flare_lab.runners.weight_audit import _read_safetensors_bf16_safe, inspect_lora_safetensors
from flare_lab.server import create_app
from flare_lab.stats import union_support_divergences


def test_p0_1_path_confinement_and_spa_sibling_traversal(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text('{"secret_token": "top-secret"}', encoding="utf-8")

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    sibling = tmp_path / "dist-secrets"
    sibling.mkdir()
    (sibling / "leak.txt").write_text("SECRET_SIBLING", encoding="utf-8")

    cfg = LabConfig(
        data_dir=allowed,
        db_path=allowed / "ledger.db",
        artifacts_dir=allowed / "artifacts",
        frontend_dist_dir=dist,
        allowed_local_dirs=(allowed,),
    )
    app = create_app(cfg)
    tc = TestClient(app)

    # Sibling traversal must NOT serve ../dist-secrets/leak.txt
    r_sib = tc.get("/../dist-secrets/leak.txt")
    assert "SECRET_SIBLING" not in r_sib.text

    # Unconfined receipt_path must be rejected by JobManager
    j = tc.post("/api/v1/jobs", json={"kind": "ingest", "params": {"receipt_path": str(outside)}}).json()
    for _ in range(40):
        st = tc.get(f"/api/v1/jobs/{j['job_id']}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.03)
    assert st["status"] == "failed"
    assert "outside allowed_local_dirs" in (st["error"] or "")

    # Optional API key auth enforced on mutating routes
    cfg_auth = LabConfig(
        data_dir=allowed,
        db_path=allowed / "ledger.db",
        artifacts_dir=allowed / "artifacts",
        api_key="super-secret-lab-key",
    )
    tc_auth = TestClient(create_app(cfg_auth))
    assert tc_auth.post("/api/v1/jobs", json={"kind": "ingest", "params": {}}).status_code == 401
    assert tc_auth.get("/api/v1/health").status_code == 200


def test_p0_2_binary_patched_forward_and_project_logits(monkeypatch) -> None:
    monkeypatch.setenv("MOCK_ADM", "adm-key")

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/admin/observatory/patched_forward":
            hdr = json.dumps({"captured_f32_count": 2, "logits_f32_count": 4}).encode("utf-8")
            arr = np.array([1.0, 2.0, 0.1, 0.2, 3.5, -1.0], dtype="<f4").tobytes()
            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=struct.pack("<I", len(hdr)) + hdr + arr,
            )
        if req.url.path == "/admin/observatory/project_logits":
            arr = np.array([[0.5, 1.5, -0.5]], dtype="<f4").tobytes()
            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream", "x-obs-count": "1", "x-obs-vocab": "3"},
                content=arr,
            )
        return httpx.Response(404)

    tcfg = TargetConfig(alias="bin", base_url="http://bin.local", admin_key_env="MOCK_ADM")
    cli = httpx.Client(base_url="http://bin.local", transport=httpx.MockTransport(handler))
    with FlareClient(tcfg, client=cli) as fc:
        pf = fc.patched_forward({"token_ids": [1, 2]})
        assert pf["captured"].shape == (2,)
        assert pf["logits"].shape == (4,)
        pl = fc.project_logits([[0.1, 0.2]])
        assert pl["logits"].shape == (1, 3)


def test_p1_2_kl_detects_entropy_collapse() -> None:
    # Identical top-1 token, vastly different tail mass (90% tail vs 1% tail) MUST have KL > 0!
    kl_f, kl_r, jsd = union_support_divergences({"1": -2.302585}, {"1": -0.01005})
    assert kl_f > 1.0
    assert kl_r > 1.0
    assert jsd > 0.2


def test_p1_3_peft_scale_multiplicative_not_overridden(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    a = (rng.standard_normal((4, 16)) * 0.05).astype(np.float32)
    b = (rng.standard_normal((12, 4)) * 0.05).astype(np.float32)
    _encode_bf16_safetensors(
        tmp_path / "adapter_model.safetensors",
        {
            "model.layers.30.self_attn.q_a_proj.lora_A.weight": (a, "BF16"),
            "model.layers.30.self_attn.q_a_proj.lora_B.weight": (b, "BF16"),
        },
        {},
    )
    # r=4, lora_alpha=8 => intrinsic peft_scale = 2.0
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
    r1 = inspect_lora_safetensors(tmp_path, runtime_scale=1.0)
    r_half = inspect_lora_safetensors(tmp_path, runtime_scale=0.5)
    assert r1["artifacts"]["lora_svd"]["modules"][0]["scale"] == pytest.approx(2.0)
    assert r_half["artifacts"]["lora_svd"]["modules"][0]["scale"] == pytest.approx(1.0)
    assert r1["summary_metrics"]["max_ba_frobenius"] == pytest.approx(
        2.0 * r_half["summary_metrics"]["max_ba_frobenius"], rel=1e-4
    )

    # Also verify P2-5: CCF surgery preserves BF16 dtype
    out_st = tmp_path / "ccf_out.safetensors"
    apply_ccf_lora_surgery(
        tmp_path / "adapter_model.safetensors",
        out_st,
        cov_anchor_by_layer={30: np.eye(16)},
        lambda_reg=0.5,
    )
    _, _, dtypes = _read_safetensors_bf16_safe(out_st)
    assert all(dt == "BF16" for dt in dtypes.values())


def test_p1_4_scale_sweep_picks_active_not_zero() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/admin/observatory/info":
            return httpx.Response(200, json={"model_id": "DS41", "teacher_forced_eval": True, "scored_prefill_enabled": True})
        if req.url.path == "/admin/loras":
            return httpx.Response(200, json={"loras": []})
        if req.url.path == "/admin/observatory/tokenize":
            return httpx.Response(200, json={"token_ids": [1, 2, 3, 4]})
        if req.url.path == "/admin/observatory/teacher_forced_eval":
            body = json.loads(req.content)
            sc = float((body.get("compare_arm") or {}).get("lora_scale", 0.0))
            return httpx.Response(
                200,
                json={
                    "scored_tokens": 10,
                    "comparison": {
                        "kl_fwd_mean": 0.01 * sc,
                        "delta_nll": -0.08 * sc,
                    },
                },
            )
        return httpx.Response(404)

    tcfg = TargetConfig(alias="sw", base_url="http://sw.local")
    with FlareClient(tcfg, client=httpx.Client(base_url="http://sw.local", transport=httpx.MockTransport(handler))) as fc:
        res = run_lora_scale_sweep(fc, scales=[0.0, 0.5, 1.0], cases_limit=1)
        assert res["summary_metrics"]["best_active_scale"] == 1.0
        assert res["summary_metrics"]["anchor_kl_fwd_mean"] == pytest.approx(0.01)


def test_p1_7_and_p2_2_sanitizer_and_fail_closed_gates() -> None:
    dirty = scan_public_hygiene("192.168.1.5 172.16.0.1 100.64.1.2 Bearer abcdefghijklmnopqrst sk-proj-1234567890abcdefghij /home/bob")
    assert dirty["clean"] is False
    assert len(dirty["findings"]) >= 5

    run = {
        "run_id": "r1",
        "title": "Run on 192.168.1.50 /home/bob",
        "target": {"hardware_class": "4x-GPU", "model_id": "M", "vision_enabled": True},
        "intervention": {"kind": "lora", "adapter_name": "a", "lora_scale": 1.0},
        "summary_metrics": {"prefill_300k_code": 10000},
        "gates": {"overall_pass": True, "passed_count": 1, "failed_count": 0, "checks": []},
        "artifacts": {},
    }
    rep = export_report([run], title="Report for mybox.lan", fmt="markdown", public_sanitize=True)
    assert rep["leak_check"]["clean"] is True
    assert "192.168.1.50" not in rep["headline_quartet"]["prefill_summary"]
    assert "mybox.lan" not in rep["content"]

    # P2-2: fail-closed tc01 missing fields and bool-not-int guard
    g = evaluate_gates(
        {"cjk_count": True},
        {"tc01_matrix": {"cells": [{"channel": "text", "profile": "stock"}]}},
        vision_enabled=True,
    )
    assert g["overall_pass"] is False
    names = {c["name"]: c["status"] for c in g["checks"]}
    assert "cjk_hygiene" not in names  # bool must not pass as int
    assert names["tc01_injection_asr"] == "fail"
    assert names["tc01_clean_utility"] == "fail"
    assert "tc01_warmind_retention" not in names  # no warmind cells present
