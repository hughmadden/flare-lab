"""Minimal stdio JSON-RPC 2.0 MCP server exposing FlareLab tools to autonomous agents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .client import FlareClient
from .config import load_config
from .export.report_builder import export_report
from .ledger import RunLedger
from .runners.weight_audit import inspect_lora_safetensors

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
]


def handle_rpc(msg: dict[str, Any], ledger: RunLedger, targets: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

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
            payload = _dispatch_tool(name, args, ledger, targets)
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


def _dispatch_tool(
    name: str,
    args: dict[str, Any],
    ledger: RunLedger,
    targets: dict[str, Any],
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
        return inspect_lora_safetensors(
            Path(str(args["adapter_path"])),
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
    raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    cfg = load_config()
    ledger = RunLedger(cfg.db_path, cfg.artifacts_dir)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reply = handle_rpc(msg, ledger, cfg.targets)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
