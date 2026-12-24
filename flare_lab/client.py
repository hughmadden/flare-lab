"""Typed HTTP client for Flare/Helios admin, observatory, overlay, and serving routes."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np

from .config import TargetConfig


class FlareClientError(RuntimeError):
    """Raised when a Flare/Helios HTTP call fails."""

    def __init__(self, status_code: int, path: str, detail: str) -> None:
        super().__init__(f"Flare HTTP {status_code} on {path}: {detail}")
        self.status_code = status_code
        self.path = path
        self.detail = detail


class FlareClient:
    """Synchronous HTTP client for Flare/Helios with explicit admin vs serving auth."""

    def __init__(
        self,
        target: TargetConfig,
        *,
        client: httpx.Client | None = None,
        admin_client: httpx.Client | None = None,
    ) -> None:
        self.target = target
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=target.base_url,
            timeout=httpx.Timeout(target.timeout_s, connect=10.0),
            follow_redirects=False,
        )
        if admin_client is not None:
            self._owns_admin_client = False
            self._admin_client = admin_client
        elif target.admin_base_url and target.admin_base_url != target.base_url and client is None:
            self._owns_admin_client = True
            self._admin_client = httpx.Client(
                base_url=target.admin_base_url,
                timeout=httpx.Timeout(target.timeout_s, connect=10.0),
                follow_redirects=False,
            )
        else:
            self._owns_admin_client = False
            self._admin_client = self._client

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
        if self._owns_admin_client:
            self._admin_client.close()

    def __enter__(self) -> FlareClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _headers(self, *, admin: bool, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": "application/json"}
        token = self.target.resolve_admin_key() if admin else self.target.resolve_serving_key()
        # Fallback for pre-v3.1 dev endpoints where serving key also guards loopback observatory
        if admin and token is None:
            token = self.target.resolve_serving_key()
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def request_json(
        self,
        method: str,
        path: str,
        *,
        admin: bool = True,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[Any, httpx.Headers, float]:
        t0 = time.perf_counter()
        http = self._admin_client if admin else self._client
        resp = http.request(
            method,
            path,
            json=payload,
            headers=self._headers(admin=admin, extra=extra_headers),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise FlareClientError(resp.status_code, path, resp.text[:500])
        data = resp.json() if resp.content else {}
        return data, resp.headers, dt_ms

    def _try_get(self, path: str, *, admin: bool = True) -> tuple[bool, Any]:
        try:
            data, _, _ = self.request_json("GET", path, admin=admin)
            return True, data
        except (FlareClientError, httpx.HTTPError):
            return False, None

    def probe(self) -> dict[str, Any]:
        """Probe target health, geometry, active overlay sockets, and Wave 2A capabilities."""
        t0 = time.perf_counter()
        obs_ok, obs_info = self._try_get("/admin/observatory/info", admin=True)
        models_ok, models_info = self._try_get("/v1/models", admin=False)
        loras_ok, loras_info = self._try_get("/admin/loras", admin=True)
        steer_ok, steer_info = self._try_get("/admin/steering", admin=True)
        router_ok, router_info = self._try_get("/admin/router_bias", admin=True)
        engram_ok, engram_info = self._try_get("/admin/engram_overlay", admin=True)
        lex_ok, lex_info = self._try_get("/admin/lexotomy", admin=True)
        traces_ok, _ = self._try_get("/admin/traces?limit=1", admin=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        reachable = obs_ok or models_ok or loras_ok
        obs = obs_info if isinstance(obs_info, dict) else {}
        caps_raw = obs.get("capabilities") if isinstance(obs.get("capabilities"), dict) else {}

        model_id = self.target.model_hint
        if obs.get("model_id") or obs.get("model"):
            model_id = str(obs.get("model_id") or obs.get("model"))
        elif isinstance(models_info, dict):
            data = models_info.get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                model_id = str(data[0]["id"])

        return {
            "alias": self.target.alias,
            "reachable": reachable,
            "latency_ms": round(dt_ms, 2),
            "model_id": model_id,
            "world_size": obs.get("world_size"),
            "num_layers": obs.get("num_layers"),
            "hidden_size": obs.get("hidden_dim", obs.get("hidden_size")),
            "vocab_size": obs.get("vocab_size"),
            "kv_max_tokens": obs.get("kv_max_tokens"),
            "kv_used_tokens": obs.get("kv_used_tokens"),
            "vision_enabled": obs.get("vision_enabled", True),
            "capabilities": {
                "observatory": obs_ok,
                "scored_prefill": bool(obs.get("scored_prefill_enabled", caps_raw.get("scored_prefill", False))),
                "teacher_forced_eval": bool(
                    obs.get("teacher_forced_eval", caps_raw.get("teacher_forced_eval", False))
                ),
                "layer_stats": bool(obs.get("layer_stats", caps_raw.get("layer_stats", False))),
                "knockout_eval": bool(obs.get("knockout_eval", caps_raw.get("knockout_eval", False))),
                "traces": bool(traces_ok or obs.get("traces", caps_raw.get("traces", False))),
                "loras": loras_ok,
                "steering": steer_ok,
                "router_bias": router_ok,
                "engram_overlay": engram_ok,
                "lexotomy": lex_ok,
            },
            "sockets": {
                "loras": loras_info if loras_ok else {},
                "steering": steer_info if steer_ok else {},
                "router_bias": router_info if router_ok else {},
                "engram_overlay": engram_info if engram_ok else {},
                "lexotomy": lex_info if lex_ok else {},
            },
            "error": None if reachable else "Target unreachable or authentication rejected",
        }

    # --- Observatory primitives ---

    def observatory_info(self) -> dict[str, Any]:
        data, _, _ = self.request_json("GET", "/admin/observatory/info", admin=True)
        return data

    def tokenize(self, text: str, *, add_bos: bool = True, parse_special: bool = True) -> list[int]:
        data, _, _ = self.request_json(
            "POST",
            "/admin/observatory/tokenize",
            admin=True,
            payload={"text": text, "add_bos": add_bos, "parse_special": parse_special},
        )
        return [int(t) for t in data["token_ids"]]

    def detokenize(self, token_ids: list[int]) -> str:
        data, _, _ = self.request_json(
            "POST",
            "/admin/observatory/detokenize",
            admin=True,
            payload={"token_ids": token_ids},
        )
        return str(data.get("text", ""))

    def render_chat(self, messages: list[dict[str, Any]], *, add_generation_prompt: bool = True) -> list[int]:
        data, _, _ = self.request_json(
            "POST",
            "/admin/observatory/render_chat",
            admin=True,
            payload={"messages": messages, "add_generation_prompt": add_generation_prompt},
        )
        return [int(t) for t in data["token_ids"]]

    def nll(self, payload: dict[str, Any]) -> dict[str, Any]:
        data, _, _ = self.request_json("POST", "/admin/observatory/nll", admin=True, payload=payload)
        return data

    def teacher_forced_eval(self, payload: dict[str, Any]) -> dict[str, Any]:
        data, _, _ = self.request_json(
            "POST", "/admin/observatory/teacher_forced_eval", admin=True, payload=payload
        )
        return data

    def _decode_framed_binary(self, resp: httpx.Response, path: str) -> dict[str, Any]:
        ct = resp.headers.get("content-type", "")
        if "json" in ct:
            return resp.json()
        raw = resp.content
        if len(raw) < 4:
            raise FlareClientError(500, path, "truncated framed binary response")
        hdr_len = struct.unpack_from("<I", raw, 0)[0]
        if 4 + hdr_len > len(raw):
            raise FlareClientError(500, path, "framed binary header length exceeds payload")
        header = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
        f32_bytes = raw[4 + hdr_len :]
        arr = np.frombuffer(f32_bytes, dtype="<f4")
        header["_raw_f32"] = arr
        return header

    def extract(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._admin_client.request(
            "POST",
            "/admin/observatory/extract",
            json=payload,
            headers=self._headers(admin=True),
        )
        if resp.status_code >= 400:
            raise FlareClientError(resp.status_code, "/admin/observatory/extract", resp.text[:500])
        header = self._decode_framed_binary(resp, "/admin/observatory/extract")
        if "_raw_f32" in header:
            arr = header.pop("_raw_f32")
            n_prompts = int(header.get("num_prompts", 1))
            n_layers = len(header.get("layers") or [])
            h_dim = int(header.get("hidden_dim", 0))
            if n_prompts > 0 and n_layers > 0 and h_dim > 0 and arr.size == n_prompts * n_layers * h_dim:
                header["vectors"] = arr.reshape((n_prompts, n_layers, h_dim))
            else:
                header["vectors"] = arr
        return header

    def layer_stats(self, payload: dict[str, Any]) -> dict[str, Any]:
        data, _, _ = self.request_json(
            "POST", "/admin/observatory/layer_stats", admin=True, payload=payload
        )
        return data

    def project_logits(self, vectors: list[list[float]], *, top_k: int = 10) -> dict[str, Any]:
        resp = self._admin_client.request(
            "POST",
            "/admin/observatory/project_logits",
            json={"vectors": vectors, "top_k": top_k},
            headers=self._headers(admin=True),
        )
        if resp.status_code >= 400:
            raise FlareClientError(resp.status_code, "/admin/observatory/project_logits", resp.text[:500])
        if "json" in resp.headers.get("content-type", ""):
            return resp.json()
        # Raw f32 LE [K, vocab_size] binary stream with X-Obs-Count / X-Obs-Vocab headers
        count = int(resp.headers.get("x-obs-count", len(vectors)))
        vocab = int(resp.headers.get("x-obs-vocab", 0))
        arr = np.frombuffer(resp.content, dtype="<f4")
        if count > 0 and vocab > 0 and arr.size == count * vocab:
            arr = arr.reshape((count, vocab))
        return {"count": count, "vocab_size": vocab, "logits": arr}

    def patched_forward(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._admin_client.request(
            "POST",
            "/admin/observatory/patched_forward",
            json=payload,
            headers=self._headers(admin=True),
        )
        if resp.status_code >= 400:
            raise FlareClientError(resp.status_code, "/admin/observatory/patched_forward", resp.text[:500])
        header = self._decode_framed_binary(resp, "/admin/observatory/patched_forward")
        if "_raw_f32" in header:
            arr = header.pop("_raw_f32")
            cap_f32 = int(header.get("captured_f32_count", header.get("f32_count", 0)) or 0)
            logit_f32 = int(header.get("logits_f32_count", 0) or 0)
            if cap_f32 > 0:
                header["captured"] = arr[:cap_f32]
            if logit_f32 > 0 and cap_f32 + logit_f32 <= arr.size:
                header["logits"] = arr[cap_f32 : cap_f32 + logit_f32]
            elif cap_f32 == 0 and arr.size > 0:
                header["logits"] = arr
        return header

    def knockout_eval(self, payload: dict[str, Any]) -> dict[str, Any]:
        data, _, _ = self.request_json(
            "POST", "/admin/observatory/knockout_eval", admin=True, payload=payload
        )
        return data

    def decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        data, _, _ = self.request_json(
            "POST", "/admin/observatory/decisions", admin=True, payload=payload
        )
        return data

    # --- Hot overlay controls ---

    def list_loras(self) -> dict[str, Any]:
        data, _, _ = self.request_json("GET", "/admin/loras", admin=True)
        return data

    def push_lora(
        self,
        name: str,
        path: str | Path | None = None,
        *,
        safetensors_base64: str | None = None,
        adapter_config: dict[str, Any] | None = None,
        slot: int | None = None,
        scale: float = 1.0,
        alias: str | None = None,
        uncensored_alias: str | None = None,
        allowed_scales: list[float] | None = None,
        span_lora_slot: int | None = None,
        span_lora_scale: float | None = None,
        steer_profile: int | None = None,
        router_profile: int | None = None,
    ) -> dict[str, Any]:
        """Hot-load a LoRA adapter via `POST /admin/loras` matching Helios `PostLoraJson` ABI."""
        if (path is None) == (safetensors_base64 is None):
            raise ValueError("Exactly one of 'path' or 'safetensors_base64' must be provided")
        payload: dict[str, Any] = {
            "name": str(name),
            "scale": float(scale),
        }
        if path is not None:
            payload["path"] = str(path)
        if safetensors_base64 is not None:
            payload["safetensors_base64"] = str(safetensors_base64)
        if adapter_config is not None:
            payload["adapter_config"] = dict(adapter_config)
        if slot is not None:
            payload["slot"] = int(slot)
        if alias is not None:
            payload["alias"] = str(alias)
        if uncensored_alias is not None:
            payload["uncensored_alias"] = str(uncensored_alias)
        if allowed_scales is not None:
            payload["allowed_scales"] = [float(s) for s in allowed_scales]
        if span_lora_slot is not None:
            payload["span_lora_slot"] = int(span_lora_slot)
        if span_lora_scale is not None:
            payload["span_lora_scale"] = float(span_lora_scale)
        if steer_profile is not None:
            payload["steer_profile"] = int(steer_profile)
        if router_profile is not None:
            payload["router_profile"] = int(router_profile)
        data, _, _ = self.request_json("POST", "/admin/loras", admin=True, payload=payload)
        return data

    def delete_lora(self, name: str, *, wait_ms: int | None = None) -> dict[str, Any]:
        """Unload a hot-loaded LoRA adapter via `DELETE /admin/loras/{name}`."""
        safe_name = quote(str(name), safe="")
        path = f"/admin/loras/{safe_name}"
        if wait_ms is not None:
            path = f"{path}?wait_ms={int(wait_ms)}"
        data, _, _ = self.request_json("DELETE", path, admin=True)
        return data

    def set_lora_scale(self, name: str, scale: float) -> dict[str, Any]:
        safe_name = quote(name, safe="")
        data, _, _ = self.request_json(
            "PATCH", f"/admin/loras/{safe_name}", admin=True, payload={"scale": scale}
        )
        return data

    def push_steering(
        self,
        profile: int | None = None,
        *,
        ablations: list[dict[str, Any]] | None = None,
        additives: list[dict[str, Any]] | None = None,
        clear: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Configure or clear dynamic 4-stream steering via `POST /admin/steering`."""
        payload: dict[str, Any] = {"clear": bool(clear)}
        if profile is not None:
            payload["profile"] = int(profile)
        if ablations is not None:
            payload["ablations"] = list(ablations)
        if additives is not None:
            payload["additives"] = list(additives)
        route = "/admin/steering?force=true" if force else "/admin/steering"
        data, _, _ = self.request_json("POST", route, admin=True, payload=payload)
        return data

    def push_router_bias(
        self,
        profile: int | None = None,
        *,
        layers: list[dict[str, Any]] | None = None,
        clear: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Configure or clear MoE router logit biases via `POST /admin/router_bias`."""
        payload: dict[str, Any] = {"clear": bool(clear)}
        if profile is not None:
            payload["profile"] = int(profile)
        if layers is not None:
            payload["layers"] = list(layers)
        route = "/admin/router_bias?force=true" if force else "/admin/router_bias"
        data, _, _ = self.request_json("POST", route, admin=True, payload=payload)
        return data

    def push_engram_overlay(
        self,
        *,
        deltas: list[dict[str, Any]] | None = None,
        untrusted_scale: float | None = None,
        untrusted_dampen: list[dict[str, Any]] | None = None,
        untrusted_marker: list[float] | None = None,
        untrusted_layer_markers: list[dict[str, Any]] | None = None,
        clear: bool = False,
    ) -> dict[str, Any]:
        """Configure or clear CPU Shadow Engram overlays via `POST /admin/engram_overlay`."""
        payload: dict[str, Any] = {"clear": bool(clear)}
        if deltas is not None:
            payload["deltas"] = list(deltas)
        if untrusted_scale is not None:
            payload["untrusted_scale"] = float(untrusted_scale)
        if untrusted_dampen is not None:
            payload["untrusted_dampen"] = list(untrusted_dampen)
        if untrusted_marker is not None:
            payload["untrusted_marker"] = [float(x) for x in untrusted_marker]
        if untrusted_layer_markers is not None:
            payload["untrusted_layer_markers"] = list(untrusted_layer_markers)
        data, _, _ = self.request_json("POST", "/admin/engram_overlay", admin=True, payload=payload)
        return data

    def list_traces(self, *, limit: int = 50) -> dict[str, Any]:
        data, _, _ = self.request_json("GET", f"/admin/traces?limit={limit}", admin=True)
        return data

    def get_trace(self, request_id: str) -> dict[str, Any]:
        safe_id = quote(request_id, safe="")
        data, _, _ = self.request_json("GET", f"/admin/traces/{safe_id}", admin=True)
        return data

    # --- Serving / Telemetry ---

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 64,
        temperature: float = 0.0,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        return_tokens_as_token_ids: bool = False,
        trace: bool = False,
        extra_body: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], str | None, float]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if logprobs:
            body["logprobs"] = True
            if top_logprobs is not None:
                body["top_logprobs"] = top_logprobs
        if return_tokens_as_token_ids:
            body["return_tokens_as_token_ids"] = True
        if extra_body:
            body.update(extra_body)
        hdrs = {"X-Flare-Trace": "1"} if trace else None
        data, resp_headers, dt_ms = self.request_json(
            "POST", "/v1/chat/completions", admin=False, payload=body, extra_headers=hdrs
        )
        req_id = resp_headers.get("x-flare-request-id") or data.get("id")
        return data, req_id, dt_ms

    def fetch_metrics(self) -> dict[str, float]:
        resp = self._client.get("/metrics", headers=self._headers(admin=False))
        if resp.status_code >= 400:
            raise FlareClientError(resp.status_code, "/metrics", resp.text[:200])
        out: dict[str, float] = {}
        for raw in resp.text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2 or "_bucket{" in parts[0]:
                continue
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                continue
        return out
