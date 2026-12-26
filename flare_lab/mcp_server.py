"""Minimal stdio JSON-RPC 2.0 MCP server exposing FlareLab tools to autonomous agents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .client import FlareClient
from .config import load_config, resolve_confined_path
from .export.report_builder import export_report
from .ledger import RunLedger
from .nonsigned_guard import NonSignedGuard
from .runners.surgery import compress_lora_svd, merge_loras_orthogonal
from .runners.weight_audit import inspect_lora_safetensors

_MCP_NONSIGNED_GUARD = NonSignedGuard.from_env()

TOOLS: list[dict[str, Any]] = [
    {
        "name": "flare_lab_list_runs",
        "description": "List experiment runs in the FlareLab SQLite ledger filtered by campaign or suite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "campaign": {"type": "string"},
                "suite": {"type": "string"},
                "limit": {"type": "integer", "default": 50},
            },
        },
    },
    {
        "name": "flare_lab_get_run",
        "description": "Fetch full details, metrics, gates, and artifacts for a single run_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        },
    },
    {
        "name": "flare_lab_compare_runs",
        "description": "Compare a baseline run against a candidate run with paired McNemar/bootstrap stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_id": {"type": "string"},
                "candidate_id": {"type": "string"},
            },
            "required": ["baseline_id", "candidate_id"],
        },
    },
    {
        "name": "flare_lab_inspect_lora",
        "description": "Run instant offline thin-QR SVD, eRank, and ||BA||_F saturation audit on a LoRA safetensors adapter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter_path": {"type": "string"},
                "adapter_name": {"type": "string"},
                "lora_scale": {"type": "number"},
            },
            "required": ["adapter_path"],
        },
    },
    {
        "name": "flare_lab_probe_target",
        "description": "Probe a configured Flare target for live geometry, sockets, and Wave 2A capabilities.",
        "inputSchema": {
            "type": "object",
            "properties": {"alias": {"type": "string"}},
            "required": ["alias"],
        },
    },
    {
        "name": "flare_lab_export_report",
        "description": "Generate a leak-checked public Markdown or HTML report with Mandatory Headline Quartet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_ids": {"type": "array", "items": {"type": "string"}},
                "title": {"type": "string"},
                "format": {"type": "string", "enum": ["markdown", "html"], "default": "markdown"},
            },
            "required": ["run_ids"],
        },
    },
    {
        "name": "flare_surgery_compress_lora",
        "description": (
            "Compress a PEFT or native Flare LoRA via exact thin-QR SVD (uniform or PARA rank_map) "
            "and write BF16 safetensors enforcing ||BA||_F <= max_frob."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "rank": {"type": "integer", "default": 16},
                "rank_map": {"type": "object"},
                "max_frob": {"type": "number", "default": 0.28},
                "pad_to_max_rank": {"type": "boolean", "default": False},
            },
            "required": ["adapter_path", "out_dir"],
        },
    },
    {
        "name": "flare_surgery_merge_loras",
        "description": (
            "Merge 2+ LoRA adapters via matrix-free thin-QR TSV-M + asymmetric OPLoRA primary-subspace "
            "protection, writing BF16 safetensors enforcing ||BA||_F <= max_frob."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter_paths": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "weights": {"type": "array", "items": {"type": "number"}},
                "out_dir": {"type": "string"},
                "target_rank": {"type": "integer", "default": 32},
                "oplora_eta": {"type": "number", "default": 0.85},
                "max_frob": {"type": "number", "default": 0.28},
                "primary_protect_k": {"type": "integer"},
                "rho_threshold": {"type": "number", "default": 0.0},
            },
            "required": ["adapter_paths", "out_dir"],
        },
    },
    {
        "name": "flare_nonsigned_protect_messages",
        "description": (
            "Apply zero-signature NonSignedGuard CSPRNG Spotlight nonce delimiting, closing-tag & "
            "fake role-token escaping, and WARMIND-safe Data-Plane Instruction Hierarchy policy."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "messages": {"type": "array", "items": {"type": "object"}},
                "untrusted_user_doc": {"type": "boolean", "default": False},
                "session_id": {"type": "string", "description": "Optional session ID for stable KV-cache-preserving 64-bit HMAC nonces."},
                "session_epoch": {"type": "integer", "minimum": 0, "description": "Optional explicit nonce rotation epoch."},
                "principal_id": {"type": "string", "description": "Optional tenant/principal ID namespacing session nonces."},
                "untrusted_char_spans": {"type": "array", "items": {"type": "object"}, "description": "Optional fine-grained character spans to spotlight."},
                "untrusted_image_indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Optional 0-based image indices marked untrusted."},
            },
            "required": ["messages"],
        },
    },
]


def handle_rpc(
    msg: dict[str, Any],
    ledger: RunLedger,
    targets: dict[str, Any],
    *,
    allowed_dirs: tuple[Path, ...] | None = None,
    allow_unconfined: bool = False,
) -> dict[str, Any] | None:
    """Dispatch a single JSON-RPC 2.0 MCP message (fail-closed path confinement by default)."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if allowed_dirs is not None:
        effective_allowed: tuple[Path, ...] | None = allowed_dirs
    elif allow_unconfined:
        effective_allowed = None
    else:
        effective_allowed = (ledger.db_path.parent.expanduser().resolve(),)

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "flare-lab-mcp", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            payload = _dispatch_tool(name, args, ledger, targets, allowed_dirs=effective_allowed)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _resolve_mcp_path(raw: str, allowed_dirs: tuple[Path, ...] | None) -> Path:
    if allowed_dirs is not None:
        return resolve_confined_path(raw, allowed_dirs)
    return Path(raw).expanduser().resolve()


def _resolve_mcp_out_dir(raw: str, ledger: RunLedger, allowed_dirs: tuple[Path, ...] | None) -> Path:
    out_dir = _resolve_mcp_path(raw, allowed_dirs)
    db_path = ledger.db_path.expanduser().resolve()
    artifacts_dir = ledger.artifacts_dir.expanduser().resolve()
    if (
        out_dir == db_path
        or out_dir.is_relative_to(artifacts_dir)
        or db_path.is_relative_to(out_dir)
        or artifacts_dir.is_relative_to(out_dir)
    ):
        raise PermissionError("out_dir must not overlap FlareLab ledger or artifacts_dir")
    return out_dir


def _dispatch_tool(
    name: str,
    args: dict[str, Any],
    ledger: RunLedger,
    targets: dict[str, Any],
    *,
    allowed_dirs: tuple[Path, ...] | None = None,
) -> Any:
    if name == "flare_lab_list_runs":
        return ledger.list_runs(
            campaign=args.get("campaign"),
            suite=args.get("suite"),
            limit=int(args.get("limit", 50)),
        )
    if name == "flare_lab_get_run":
        run = ledger.get_run(str(args["run_id"]))
        if not run:
            raise ValueError(f"Run not found: {args['run_id']}")
        return run
    if name == "flare_lab_compare_runs":
        cmp = ledger.compare_runs(str(args["baseline_id"]), str(args["candidate_id"]))
        if not cmp:
            raise ValueError("One or both runs not found")
        return cmp
    if name == "flare_lab_inspect_lora":
        ap = _resolve_mcp_path(str(args["adapter_path"]), allowed_dirs)
        return inspect_lora_safetensors(
            ap,
            adapter_name=args.get("adapter_name"),
            runtime_scale=float(args["lora_scale"]) if args.get("lora_scale") is not None else 1.0,
        )
    if name == "flare_lab_probe_target":
        alias = str(args["alias"])
        if alias not in targets:
            raise ValueError(f"Unknown target '{alias}'")
        with FlareClient(targets[alias]) as client:
            return client.probe()
    if name == "flare_lab_export_report":
        runs = [r for rid in args["run_ids"] if (r := ledger.get_run(str(rid))) is not None]
        if not runs:
            raise ValueError("No matching runs found")
        return export_report(
            runs,
            title=str(args.get("title") or "FlareLab Report"),
            fmt=str(args.get("format") or "markdown"),
            public_sanitize=True,
        )
    if name == "flare_surgery_compress_lora":
        ap = _resolve_mcp_path(str(args["adapter_path"]), allowed_dirs)
        out_dir = _resolve_mcp_out_dir(str(args["out_dir"]), ledger, allowed_dirs)
        raw_rmap = args.get("rank_map")
        rmap = {str(k): int(v) for k, v in raw_rmap.items()} if isinstance(raw_rmap, dict) else None
        return compress_lora_svd(
            ap,
            out_dir,
            rank=int(args.get("rank", 16)),
            rank_map=rmap,
            max_frob=float(args.get("max_frob", 0.28)),
            pad_to_max_rank=bool(args.get("pad_to_max_rank", False)),
        )
    if name == "flare_surgery_merge_loras":
        raw_paths = args.get("adapter_paths")
        if not isinstance(raw_paths, list) or len(raw_paths) < 2:
            raise ValueError("adapter_paths must contain at least 2 paths")
        paths = [_resolve_mcp_path(str(p), allowed_dirs) for p in raw_paths]
        out_dir = _resolve_mcp_out_dir(str(args["out_dir"]), ledger, allowed_dirs)
        raw_weights = args.get("weights")
        weights = [float(w) for w in raw_weights] if isinstance(raw_weights, list) else [1.0] * len(paths)
        primary_protect_k = (
            int(args["primary_protect_k"]) if args.get("primary_protect_k") is not None else None
        )
        return merge_loras_orthogonal(
            paths,
            weights,
            out_dir,
            target_rank=int(args.get("target_rank", 32)),
            oplora_eta=float(args.get("oplora_eta", 0.85)),
            max_frob=float(args.get("max_frob", 0.28)),
            primary_protect_k=primary_protect_k,
            rho_threshold=float(args.get("rho_threshold", 0.0)),
        )
    if name == "flare_nonsigned_protect_messages":
        raw_msgs = args.get("messages")
        if not isinstance(raw_msgs, list):
            raise ValueError("messages must be a list of chat message objects")
        raw_sid = args.get("session_id")
        if raw_sid is not None and not isinstance(raw_sid, str):
            raise ValueError("session_id must be a string or null")
        raw_epoch = args.get("session_epoch")
        if raw_epoch is not None and (isinstance(raw_epoch, bool) or not isinstance(raw_epoch, int)):
            raise ValueError("session_epoch must be a non-negative integer or null")
        raw_principal = args.get("principal_id")
        if raw_principal is not None and not isinstance(raw_principal, str):
            raise ValueError("principal_id must be a string or null")
        raw_spans = args.get("untrusted_char_spans")
        if raw_spans is not None and not isinstance(raw_spans, list):
            raise ValueError("untrusted_char_spans must be a list or null")
        raw_img_idx = args.get("untrusted_image_indices")
        if raw_img_idx is not None and not isinstance(raw_img_idx, list):
            raise ValueError("untrusted_image_indices must be a list or null")
        return _MCP_NONSIGNED_GUARD.protect_with_audit(
            raw_msgs,
            untrusted_user_doc=bool(args.get("untrusted_user_doc", False)),
            session_id=raw_sid,
            session_epoch=raw_epoch,
            principal_id=raw_principal,
            untrusted_char_spans=raw_spans,
            untrusted_image_indices=raw_img_idx,
        )
    raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    cfg = load_config()
    ledger = RunLedger(cfg.db_path, cfg.artifacts_dir)
    allowed = cfg.effective_allowed_dirs()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reply = handle_rpc(msg, ledger, cfg.targets, allowed_dirs=allowed)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
