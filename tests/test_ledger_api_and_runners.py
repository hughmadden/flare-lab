"""End-to-end tests for SQLite RunLedger, FastAPI routes, mock Flare runners, Report leak scanner, and MCP."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from flare_lab.client import FlareClient
from flare_lab.config import LabConfig, TargetConfig
from flare_lab.export.report_builder import export_report, scan_public_hygiene
from flare_lab.ledger import RunLedger
from flare_lab.mcp_server import handle_rpc
from flare_lab.runners.calibration_lav import run_decision_calibration
from flare_lab.runners.causal import run_matched_norm_knockout
from flare_lab.runners.fidelity_kl import run_fidelity_kl
from flare_lab.runners.ingest import ingest_receipt_file
from flare_lab.runners.layer_drift import run_layer_drift
from flare_lab.server import create_app


def _make_mock_flare_transport(*, wave2a: bool = True) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/admin/observatory/info":
            return httpx.Response(
                200,
                json={
                    "model": "DeepSeek-V4.1-Flash-1214",
                    "world_size": 4,
                    "num_layers": 4,
                    "hidden_size": 8,
                    "vocab_size": 129280,
                    "kv_max_tokens": 17930000,
                    "kv_used_tokens": 1024,
                    "vision_enabled": True,
                    "scored_prefill_enabled": True,
                    "teacher_forced_eval": wave2a,
                    "layer_stats": wave2a,
                    "knockout_eval": wave2a,
                    "traces": wave2a,
                },
            )
        if path == "/admin/loras":
            if not request.headers.get("authorization"):
                return httpx.Response(401, json={"error": "unauthorized"})
            return httpx.Response(200, json={"max_slots": 8, "slots": []})
        if path in ("/admin/steering", "/admin/router_bias", "/admin/engram_overlay", "/admin/lexotomy", "/admin/traces"):
            return httpx.Response(200, json={"ok": True, "items": []})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "DeepSeek-V4.1-Flash-1214"}]})
        if path == "/admin/observatory/tokenize":
            body = json.loads(request.content)
            toks = [100 + i for i in range(max(4, min(16, len(body["text"].split()))))]
            return httpx.Response(200, json={"token_ids": toks})
        if path == "/admin/observatory/teacher_forced_eval":
            return httpx.Response(
                200,
                json={
                    "scored_tokens": 12,
                    "nll": 1.15,
                    "comparison": {
                        "kl_fwd_mean": 0.0042,
                        "kl_rev_mean": 0.0048,
                        "jsd_mean": 0.0011,
                        "kl_fwd_p95": 0.011,
                        "delta_nll": -0.05,
                        "top1_flip_rate": 0.02,
                        "top5_flip_rate": 0.0,
                        "rank_shift_mean": 0.1,
                        "per_token_kl_fwd": [0.001, 0.003, 0.0042, 0.008],
                        "worst_positions": [
                            {
                                "position": 3,
                                "token_id": 103,
                                "kl_fwd": 0.011,
                                "base_top5": [{"token": "103", "prob": 0.8}],
                                "cand_top5": [{"token": "103", "prob": 0.72}],
                            }
                        ],
                    },
                },
            )
        if path == "/admin/observatory/layer_stats":
            body = json.loads(request.content)
            layers = body.get("layers", [0, 1, 2, 3])
            return httpx.Response(
                200,
                json={
                    "comparison": [
                        {"layer": l, "rel_l2_drift": 0.01 * (l + 1), "cosine": 0.999 - 0.001 * l, "rms_ratio": 1.0 + 0.005 * l}
                        for l in layers
                    ]
                },
            )
        if path == "/admin/observatory/knockout_eval":
            return httpx.Response(
                200,
                json={
                    "baseline_nll": 1.2,
                    "target_nll": 1.65,
                    "target_delta_nll": 0.45,
                    "random_delta_nlls": [0.02, 0.03, 0.01, 0.025],
                    "random_mean": 0.02125,
                    "random_std": 0.0085,
                    "causal_ratio": 21.17,
                    "z_score": 50.4,
                },
            )
        if path == "/admin/observatory/decisions":
            body = json.loads(request.content)
            n_q = len(body["questions"])
            rows = [{"option_logprobs": [-0.3, -1.8, -2.5, -3.1], "valid_mass": 0.94} for _ in range(n_q)]
            return httpx.Response(200, json={"results": rows})
        return httpx.Response(404, json={"error": f"unmocked {path}"})

    return httpx.MockTransport(handler)


def test_runners_against_mock_wave2a_flare(monkeypatch) -> None:
    monkeypatch.setenv("MOCK_ADMIN_KEY", "test-admin-token")
    tcfg = TargetConfig(
        alias="mock-tp4",
        base_url="http://mock.local",
        hardware_class="4x-GB10-SM121-TP4",
        model_hint="DeepSeek-V4.1-Flash-1214",
        admin_key_env="MOCK_ADMIN_KEY",
    )
    http_client = httpx.Client(base_url="http://mock.local", transport=_make_mock_flare_transport(wave2a=True))
    with FlareClient(tcfg, client=http_client) as fc:
        probe = fc.probe()
        assert probe["reachable"] is True
        assert probe["capabilities"]["teacher_forced_eval"] is True
        assert probe["capabilities"]["knockout_eval"] is True

        kl = run_fidelity_kl(
            fc,
            baseline_arm={"lora_scale": 0.0},
            candidate_arm={"lora_scale": 1.0},
        )
        assert kl["artifacts"]["kl_domains"]["mode"] == "teacher_forced_eval"
        assert kl["summary_metrics"]["anchor_kl_fwd_mean"] == 0.00405

        drift = run_layer_drift(
            fc,
            baseline_arm={"lora_scale": 0.0},
            candidate_arm={"lora_scale": 1.0},
            anchor_prompts=["anchor prompt"],
            target_prompts=["target prompt"],
            layers=[0, 1, 2, 3],
        )
        assert drift["artifacts"]["layer_drift"]["layers"] == [0, 1, 2, 3]

        ko = run_matched_norm_knockout(
            fc, prompt="test prompt", layer=2, direction=[1.0] + [0.0] * 7, n_random=4
        )
        assert ko["summary_metrics"]["causal_ratio"] > 10.0

        cal = run_decision_calibration(fc)
        assert 0.0 <= cal["summary_metrics"]["ece"] <= 1.0


def test_ledger_api_ingest_report_and_mcp(tmp_path: Path) -> None:
    cfg = LabConfig(
        data_dir=tmp_path,
        db_path=tmp_path / "ledger.db",
        artifacts_dir=tmp_path / "artifacts",
        targets={},
    )
    app = create_app(cfg)
    ledger: RunLedger = app.state.ledger

    r1 = ledger.record_run(
        campaign="tinyerc3",
        suite="decision_calibration",
        title="Stock Baseline",
        target={"endpoint_alias": "sim", "hardware_class": "4x-GB10-SM121-TP4", "model_id": "DS41", "vision_enabled": True, "reasoning_mode": "thinking", "reasoning_effort": "high"},
        intervention={"kind": "baseline", "adapter_name": "stock", "lora_scale": 0.0},
        summary_metrics={"anchor_kl_fwd_mean": 0.0, "pmi_accuracy": 0.67, "decode_c1_code": 84.1, "decode_c1_prose": 75.1, "cjk_count": 0},
        artifacts={"calibration_ece": {"ece": 0.08, "brier": 0.14, "raw_accuracy": 0.5, "pmi_accuracy": 0.67, "valid_mass_mean": 0.92, "bins": [], "questions": [{"id": "q1", "pmi_p": 0.6, "correct": True}, {"id": "q2", "pmi_p": 0.4, "correct": False}]}},
        is_baseline=True,
    )
    r2 = ledger.record_run(
        campaign="tinyerc3",
        suite="decision_calibration",
        title="TinyERC3 Active",
        target={"endpoint_alias": "sim", "hardware_class": "4x-GB10-SM121-TP4", "model_id": "DS41", "vision_enabled": True, "reasoning_mode": "thinking", "reasoning_effort": "high"},
        intervention={"kind": "lora_overlay", "adapter_name": "tinyerc3", "lora_scale": 1.0},
        summary_metrics={"anchor_kl_fwd_mean": 0.0044, "pmi_accuracy": 1.0, "decode_c1_code": 75.8, "decode_c1_prose": 66.0, "cjk_count": 0},
        artifacts={"calibration_ece": {"ece": 0.04, "brier": 0.06, "raw_accuracy": 0.83, "pmi_accuracy": 1.0, "valid_mass_mean": 0.95, "bins": [], "questions": [{"id": "q1", "pmi_p": 0.9, "correct": True}, {"id": "q2", "pmi_p": 0.85, "correct": True}]}},
    )

    # Ingest a mock security JSON
    sec_fp = tmp_path / "live-security.json"
    sec_fp.write_text(
        json.dumps({"checks": {"item1_admin_auth": {"pass": True, "detail": "401/200"}, "n1_stored_responses": {"pass": True}}}),
        encoding="utf-8",
    )
    r3 = ingest_receipt_file(ledger, sec_fp, campaign="security", hardware_class="8x-4090D-SM89-TP8")
    assert r3["gates"]["overall_pass"] is True

    tc = TestClient(app)
    assert tc.get("/api/v1/health").json()["db_runs"] == 3
    assert len(tc.get("/api/v1/runs").json()["runs"]) == 3

    cmp_resp = tc.get(f"/api/v1/compare?baseline={r1['run_id']}&candidate={r2['run_id']}")
    assert cmp_resp.status_code == 200
    cmp = cmp_resp.json()
    assert cmp["paired_stats"]["n_paired"] == 2
    assert any(d["metric"] == "pmi_accuracy" and d["direction"] == "improved" for d in cmp["metric_deltas"])

    # Report export + public leak scanner
    rep = tc.post(
        "/api/v1/reports/export",
        json={"run_ids": [r1["run_id"], r2["run_id"]], "title": "TinyERC3 Report", "format": "markdown", "public_sanitize": True},
    ).json()
    assert rep["leak_check"]["clean"] is True
    assert "Executive Headline Quartet" in rep["content"]

    dirty = scan_public_hygiene("Connect to https://internal.lan or 10.1.2.3 at /home/alice/secret")
    assert dirty["clean"] is False
    assert len(dirty["findings"]) >= 3

    # MCP JSON-RPC dispatch
    init_reply = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, ledger, {})
    assert init_reply is not None and init_reply["result"]["serverInfo"]["name"] == "flare-lab-mcp"
    list_reply = handle_rpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "flare_lab_list_runs", "arguments": {"campaign": "tinyerc3"}}},
        ledger,
        {},
    )
    assert list_reply is not None and not list_reply["result"].get("isError")

    # Background job submission (ingest)
    j_resp = tc.post("/api/v1/jobs", json={"kind": "ingest", "params": {"receipt_path": str(sec_fp), "campaign": "job-test"}}).json()
    for _ in range(40):
        st = tc.get(f"/api/v1/jobs/{j_resp['job_id']}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed"
    assert st["run_id"] is not None
