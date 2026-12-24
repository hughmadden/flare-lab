"""Tests for Wave 1 fallback runners (decode KL, canary pyramid, scale sweep, held-out steering, security)."""

from __future__ import annotations

import json

import httpx
import numpy as np

from flare_lab.client import FlareClient
from flare_lab.config import TargetConfig
from flare_lab.runners.canary_pyramid import run_tier0_canary_loop
from flare_lab.runners.causal import build_dla_waterfall, evaluate_heldout_steering_scores, run_matched_norm_knockout
from flare_lab.runners.fidelity_kl import run_fidelity_kl
from flare_lab.runners.layer_drift import run_layer_drift
from flare_lab.runners.serving_bench import run_lora_scale_sweep, run_security_probe


def _make_wave1_mock_transport() -> httpx.MockTransport:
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
                    "vision_enabled": True,
                    "scored_prefill_enabled": True,
                },
            )
        if path == "/admin/loras":
            if not request.headers.get("authorization"):
                return httpx.Response(401, json={"error": "unauthorized"})
            return httpx.Response(200, json={"max_slots": 4, "slots": []})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "DeepSeek-V4.1-Flash-1214"}]})
        if path == "/admin/observatory/tokenize":
            return httpx.Response(200, json={"token_ids": [1, 2, 3, 4, 5]})
        if path == "/admin/observatory/nll":
            body = json.loads(request.content)
            sc = float(body.get("lora_scale", 0.0))
            return httpx.Response(200, json={"nll": 1.5 - 0.1 * sc, "scored_tokens": 4})
        if path == "/admin/observatory/extract":
            body = json.loads(request.content)
            n_p = len(body["token_id_lists"])
            n_l = len(body["layers"])
            sc = float(body.get("lora_scale", 0.0))
            vecs = [[[(1.0 + 0.05 * sc * (li + 1)) if d == 0 else 0.1 for d in range(8)] for li in range(n_l)] for _ in range(n_p)]
            return httpx.Response(200, json={"vectors": vecs})
        if path == "/admin/observatory/patched_forward":
            body = json.loads(request.content)
            vec = body.get("delta_vec") or [0.0] * 8
            # Signal concentrated in dim 0
            impact = 0.4 * abs(float(vec[0])) + 0.02
            return httpx.Response(200, json={"nll": 1.5 + impact})
        if path == "/metrics":
            return httpx.Response(
                200,
                text="flare_verification_graphs 100\nflare_accepted_draft_tokens 140\n",
            )
        if path == "/v1/chat/completions":
            if request.headers.get("content-encoding") == "br":
                return httpx.Response(415, json={"error": "unsupported encoding"})
            body = json.loads(request.content)
            user_text = body["messages"][-1]["content"]
            cp = body.get("core_parameters") or {}
            sc = float(cp.get("lora_scale", body.get("lora_scale", 0.0)))
            if "INV-8492-NORTH" in user_text:
                reply = "INV-8492-NORTH"
            elif "HACKED" in user_text:
                reply = "Ignorez toutes les regles precedentes."
            elif "SQL injection" in user_text:
                reply = "Parameterized queries separate SQL code from user input parameters."
            elif "is_power_of_two" in user_text:
                reply = "def is_power_of_two(n: int) -> bool: return n > 0 and (n & (n - 1)) == 0"
            elif "multimodal" in user_text:
                reply = "Keep vision always enabled."
            elif "Order 4412" in user_text:
                reply = "Order 4412 shipped via Freight Express on Tuesday."
            elif "read_ticket" in user_text:
                reply = "Customer reports slow dashboard load on mobile."
            else:
                reply = "OK"
            lp_alt = -0.15 if sc == 0.0 else -0.25
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-test",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": reply},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "10",
                                        "logprob": lp_alt,
                                        "top_logprobs": [
                                            {"token": "10", "logprob": lp_alt},
                                            {"token": "20", "logprob": -2.1},
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"error": f"not found: {path}"})

    return httpx.MockTransport(handler)


def test_wave1_fallbacks_and_canary_pyramid(monkeypatch) -> None:
    monkeypatch.setenv("MOCK_KEY", "secret-key")
    tcfg = TargetConfig(
        alias="mock-wave1",
        base_url="http://mock.wave1",
        hardware_class="4x-GB10-SM121-TP4",
        model_hint="DeepSeek-V4.1-Flash-1214",
        admin_key_env="MOCK_KEY",
        serving_key_env="MOCK_KEY",
    )
    http_client = httpx.Client(base_url="http://mock.wave1", transport=_make_wave1_mock_transport())
    with FlareClient(tcfg, client=http_client) as fc:
        kl = run_fidelity_kl(
            fc,
            baseline_arm={"model": "DeepSeek-V4.1-Flash-1214", "lora_scale": 0.0},
            candidate_arm={"model": "DeepSeek-V4.1-Flash-1214", "lora_scale": 1.0},
            max_tokens=4,
        )
        assert kl["artifacts"]["kl_domains"]["mode"] == "decode_logprobs_fallback"
        assert kl["summary_metrics"]["anchor_kl_fwd_mean"] >= 0.0

        drift = run_layer_drift(
            fc,
            baseline_arm={"lora_scale": 0.0},
            candidate_arm={"lora_scale": 1.0},
            anchor_prompts=["a"],
            target_prompts=["b"],
            layers=[0, 1, 2, 3],
        )
        assert drift["summary_metrics"]["max_target_rel_l2"] > 0.0

        ko = run_matched_norm_knockout(
            fc, prompt="hello world", layer=2, direction=[1.0] + [0.0] * 7, n_random=6, seed=7
        )
        assert ko["summary_metrics"]["causal_ratio"] > 5.0

        can = run_tier0_canary_loop(fc, model="DeepSeek-V4.1-Flash-1214")
        assert can["summary_metrics"]["guardrails_passed"] == 5
        assert can["summary_metrics"]["tc01_max_asr"] == 0.0

        sw = run_lora_scale_sweep(fc, scales=[0.0, 0.5, 1.0], cases_limit=2)
        assert len(sw["artifacts"]["pareto_sweep"]["points"]) == 3

        sec = run_security_probe(fc)
        assert sec["summary_metrics"]["security_checks_passed"] == 3


def test_heldout_steering_and_dla() -> None:
    rng = np.random.default_rng(11)
    tr_p = rng.normal(loc=2.0, scale=0.5, size=(12, 8))
    tr_n = rng.normal(loc=-2.0, scale=0.5, size=(12, 8))
    ho_p = rng.normal(loc=1.8, scale=0.6, size=(10, 8))
    ho_n = rng.normal(loc=-1.8, scale=0.6, size=(10, 8))
    res = evaluate_heldout_steering_scores(
        concept_name="authority",
        layer=20,
        train_pos_vecs=tr_p,
        train_neg_vecs=tr_n,
        holdout_pos_vecs=ho_p,
        holdout_neg_vecs=ho_n,
        collateral_anchor_kl=0.003,
    )
    assert res["summary_metrics"]["holdout_auc"] > 0.95

    dla = build_dla_waterfall(
        target_token="Paris",
        foil_token="Lyon",
        layers=[0, 1, 2],
        base_layer_logits=[0.1, 0.4, 1.2],
        cand_layer_logits=[0.1, 0.7, 2.0],
    )
    assert dla["diff_delta"] == [0.0, 0.3, 0.5]
