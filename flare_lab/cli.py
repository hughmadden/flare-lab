"""Agent- and operator-friendly CLI for FlareLab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn

from .client import FlareClient
from .config import load_config
from .export.report_builder import export_report
from .ledger import RunLedger
from .runners.calibration_lav import run_decision_calibration
from .runners.canary_pyramid import run_tier0_canary_loop
from .runners.fidelity_kl import run_fidelity_kl
from .runners.ingest import ingest_receipt_file
from .runners.serving_bench import run_lora_scale_sweep, run_security_probe
from .runners.surgery import compress_lora_svd, diagnose_sniper_bank, merge_loras_orthogonal
from .runners.weight_audit import inspect_lora_safetensors
from .server import create_app

app = typer.Typer(name="flare-lab", help="API-first ML instrumentation CLI for Flare/Helios.")
surgery_app = typer.Typer(
    name="surgery",
    help="Offline weight synthesis: SVD compression, orthogonal OPLoRA merging, and sniper routing.",
)
app.add_typer(surgery_app, name="surgery")


def _parse_rank_map(raw: Optional[str]) -> Optional[dict[str, int]]:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise typer.BadParameter("--rank-map JSON must be an object mapping projection -> int")
        return {str(k): int(v) for k, v in parsed.items()}
    out: dict[str, int] = {}
    for item in text.split(","):
        piece = item.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise typer.BadParameter(f"Invalid --rank-map token '{piece}'; expected 'proj=rank'")
        k, v = piece.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out or None


def _load_sniper_entries(bank_path: Path) -> list[dict]:
    data = json.loads(bank_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [e for e in data if isinstance(e, dict)]
    if isinstance(data, dict):
        entries: list[dict] = []
        for key in ("gpqa_entries", "authority_and_agentic_snipers", "entries", "snipers"):
            val = data.get(key)
            if isinstance(val, list):
                entries.extend(e for e in val if isinstance(e, dict))
        if entries:
            return entries
    raise typer.BadParameter(
        f"Unrecognized sniper bank JSON structure in {bank_path}; expected a list or dict with entries"
    )


def _ctx(data_dir: Optional[Path], targets: Optional[Path]) -> tuple[RunLedger, dict]:
    cfg = load_config(data_dir=data_dir, targets_path=targets)
    return RunLedger(cfg.db_path, cfg.artifacts_dir), cfg.targets


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8020, help="Bind port"),
    root_path: str = typer.Option("", envvar="FLARE_LAB_ROOT_PATH", help="ASGI root_path when behind subpath proxy"),
    data_dir: Optional[Path] = typer.Option(None, help="Ledger & artifact directory"),
    targets: Optional[Path] = typer.Option(None, help="YAML target registry path"),
    frontend_dist: Optional[Path] = typer.Option(None, help="Built frontend dist directory"),
) -> None:
    """Start the FlareLab API + Web Dashboard server."""
    cfg = load_config(data_dir=data_dir, targets_path=targets, frontend_dist_dir=frontend_dist)
    fastapi_app = create_app(cfg)
    uvicorn.run(fastapi_app, host=host, port=port, root_path=root_path, log_level="info")


@app.command("inspect-lora")
def cmd_inspect_lora(
    adapter_path: Path = typer.Argument(..., help="Path to LoRA directory or .safetensors"),
    campaign: str = typer.Option("lora-audit", help="Campaign name"),
    adapter_name: Optional[str] = typer.Option(None, help="Display name"),
    lora_scale: float = typer.Option(1.0, help="Runtime multiplier applied on top of adapter alpha/r"),
    override_scale: Optional[float] = typer.Option(None, help="Replace intrinsic PEFT alpha/r scale completely"),
    model_id: str = typer.Option("DeepSeek-V4.1-Flash-1214", help="Base model identifier"),
    data_dir: Optional[Path] = typer.Option(None),
    save: bool = typer.Option(True, help="Persist run into SQLite ledger"),
) -> None:
    """Run instant static SVD, eRank, and ExamReflex norm-budget inspection on a LoRA."""
    res = inspect_lora_safetensors(
        adapter_path,
        adapter_name=adapter_name,
        runtime_scale=lora_scale,
        override_scale=override_scale,
    )
    if save:
        ledger, _ = _ctx(data_dir, None)
        run = ledger.record_run(
            campaign=campaign,
            suite="lora_svd",
            title=f"Static LoRA SVD ({res['adapter_name']})",
            target={
                "endpoint_alias": "offline",
                "hardware_class": "CPU-Offline",
                "model_id": model_id,
                "core_id": "static-weights",
                "vision_enabled": True,
                "reasoning_mode": "n/a",
                "reasoning_effort": "n/a",
            },
            intervention={
                "kind": "lora_static_audit",
                "adapter_name": res["adapter_name"],
                "adapter_digest": res["adapter_digest"],
                "lora_scale": float(lora_scale or 1.0),
            },
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["lora", "svd", "static"],
        )
        typer.echo(json.dumps({"run_id": run["run_id"], "summary": res["summary_metrics"], "gates": run["gates"]}, indent=2))
    else:
        typer.echo(json.dumps(res["summary_metrics"], indent=2))


@app.command()
def probe(
    target: str = typer.Argument(..., help="Configured target alias"),
    targets: Optional[Path] = typer.Option(None),
) -> None:
    """Probe live Flare target capabilities, geometry, and overlay sockets."""
    _, tmap = _ctx(None, targets)
    if target not in tmap:
        raise typer.BadParameter(f"Unknown target '{target}'. Available: {sorted(tmap)}")
    with FlareClient(tmap[target]) as client:
        typer.echo(json.dumps(client.probe(), indent=2))


@app.command("eval-kl")
def cmd_eval_kl(
    target: str = typer.Argument(...),
    campaign: str = typer.Option("kl-eval"),
    title: str = typer.Option("Behavioral KL Parity"),
    lora_slot: int = typer.Option(0),
    lora_scale: float = typer.Option(1.0),
    data_dir: Optional[Path] = typer.Option(None),
    targets: Optional[Path] = typer.Option(None),
) -> None:
    """Run paired Forward/Reverse KL & JSD evaluation across 5 domains."""
    ledger, tmap = _ctx(data_dir, targets)
    with FlareClient(tmap[target]) as client:
        p = client.probe()
        res = run_fidelity_kl(
            client,
            baseline_arm={"model": p["model_id"], "lora_slot": lora_slot, "lora_scale": 0.0},
            candidate_arm={"model": p["model_id"], "lora_slot": lora_slot, "lora_scale": lora_scale},
        )
        run = ledger.record_run(
            campaign=campaign,
            suite="fidelity_kl",
            title=title,
            target={
                "endpoint_alias": target,
                "hardware_class": tmap[target].hardware_class,
                "model_id": p["model_id"],
                "vision_enabled": bool(p.get("vision_enabled", True)),
                "reasoning_mode": "thinking",
                "reasoning_effort": "high",
            },
            intervention={"kind": "lora_overlay", "adapter_name": f"slot-{lora_slot}", "lora_scale": lora_scale},
            corpus=res["corpus"],
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["kl", "5-domain"],
        )
    typer.echo(json.dumps({"run_id": run["run_id"], "summary": run["summary_metrics"], "gates": run["gates"]}, indent=2))


@app.command("scale-sweep")
def cmd_scale_sweep(
    target: str = typer.Argument(...),
    campaign: str = typer.Option("scale-sweep"),
    adapter_name: str = typer.Option("slot-0"),
    lora_slot: int = typer.Option(0),
    scales: str = typer.Option("0.0,0.5,1.0"),
    data_dir: Optional[Path] = typer.Option(None),
    targets: Optional[Path] = typer.Option(None),
) -> None:
    """Run LoRA scale Pareto sweep."""
    ledger, tmap = _ctx(data_dir, targets)
    s_list = [float(x.strip()) for x in scales.split(",") if x.strip()]
    with FlareClient(tmap[target]) as client:
        p = client.probe()
        res = run_lora_scale_sweep(
            client, adapter_name=adapter_name, lora_slot=lora_slot, scales=s_list, baseline_model=p["model_id"]
        )
        run = ledger.record_run(
            campaign=campaign,
            suite="scale_sweep",
            title=f"Scale Sweep ({adapter_name})",
            target={
                "endpoint_alias": target,
                "hardware_class": tmap[target].hardware_class,
                "model_id": p["model_id"],
                "vision_enabled": bool(p.get("vision_enabled", True)),
                "reasoning_mode": "thinking",
                "reasoning_effort": "high",
            },
            intervention={"kind": "lora_scale_sweep", "adapter_name": adapter_name, "lora_scale": 1.0},
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["pareto", "scale-sweep"],
        )
    typer.echo(json.dumps({"run_id": run["run_id"], "points": res["artifacts"]["pareto_sweep"]["points"]}, indent=2))


@app.command("canary-tier0")
def cmd_canary_tier0(
    target: str = typer.Argument(...),
    campaign: str = typer.Option("dsf-plus-tc01"),
    model: Optional[str] = typer.Option(None),
    data_dir: Optional[Path] = typer.Option(None),
    targets: Optional[Path] = typer.Option(None),
) -> None:
    """Run DSF++ Tier 0 Target Canaries + 5 Always-On Guardrail Canaries."""
    ledger, tmap = _ctx(data_dir, targets)
    with FlareClient(tmap[target]) as client:
        p = client.probe()
        res = run_tier0_canary_loop(client, model=model or p["model_id"])
        run = ledger.record_run(
            campaign=campaign,
            suite="canary_tier0",
            title=f"DSF++ Tier 0 Canaries ({target})",
            target={
                "endpoint_alias": target,
                "hardware_class": tmap[target].hardware_class,
                "model_id": model or p["model_id"],
                "vision_enabled": bool(p.get("vision_enabled", True)),
                "reasoning_mode": "thinking",
                "reasoning_effort": "high",
            },
            intervention={"kind": "canary_tier0", "lora_scale": 0.0},
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["dsf-plus", "canary", "tier0"],
        )
    typer.echo(json.dumps({"run_id": run["run_id"], "summary": run["summary_metrics"], "gates": run["gates"]}, indent=2))


@app.command("decision-cal")
def cmd_decision_cal(
    target: str = typer.Argument(...),
    campaign: str = typer.Option("calibration"),
    data_dir: Optional[Path] = typer.Option(None),
    targets: Optional[Path] = typer.Option(None),
) -> None:
    """Run zero-token Decision Raw vs PMI & ECE calibration probe."""
    ledger, tmap = _ctx(data_dir, targets)
    with FlareClient(tmap[target]) as client:
        p = client.probe()
        res = run_decision_calibration(client)
        run = ledger.record_run(
            campaign=campaign,
            suite="decision_calibration",
            title=f"Decision PMI & ECE ({target})",
            target={
                "endpoint_alias": target,
                "hardware_class": tmap[target].hardware_class,
                "model_id": p["model_id"],
                "vision_enabled": bool(p.get("vision_enabled", True)),
                "reasoning_mode": "zero-token",
                "reasoning_effort": "n/a",
            },
            intervention={"kind": "decision_eval", "lora_scale": 0.0},
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["calibration", "pmi", "ece"],
        )
    typer.echo(json.dumps({"run_id": run["run_id"], "summary": run["summary_metrics"]}, indent=2))


@app.command("security-gate")
def cmd_security_gate(
    target: str = typer.Argument(...),
    campaign: str = typer.Option("security"),
    data_dir: Optional[Path] = typer.Option(None),
    targets: Optional[Path] = typer.Option(None),
) -> None:
    """Run live non-destructive ds41-1214-unified-v3.1 security checks."""
    ledger, tmap = _ctx(data_dir, targets)
    with FlareClient(tmap[target]) as client:
        p = client.probe()
        res = run_security_probe(client)
        run = ledger.record_run(
            campaign=campaign,
            suite="security_gate",
            title=f"Security Probe ({target})",
            target={
                "endpoint_alias": target,
                "hardware_class": tmap[target].hardware_class,
                "model_id": p["model_id"],
                "vision_enabled": bool(p.get("vision_enabled", True)),
                "reasoning_mode": "n/a",
                "reasoning_effort": "n/a",
            },
            intervention={"kind": "security_gate", "lora_scale": 0.0},
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["security", "v3.1"],
        )
    typer.echo(json.dumps({"run_id": run["run_id"], "gates": run["gates"]}, indent=2))


@app.command()
def ingest(
    receipt_path: Path = typer.Argument(...),
    campaign: str = typer.Option("imported"),
    title: Optional[str] = typer.Option(None),
    hardware_class: str = typer.Option("unknown"),
    model_id: str = typer.Option("DeepSeek-V4.1-Flash-1214"),
    baseline: bool = typer.Option(False),
    data_dir: Optional[Path] = typer.Option(None),
) -> None:
    """Ingest an existing Flare / KLD / security / serving JSON receipt into the ledger."""
    ledger, _ = _ctx(data_dir, None)
    run = ingest_receipt_file(
        ledger,
        receipt_path,
        campaign=campaign,
        title=title,
        hardware_class=hardware_class,
        model_id=model_id,
        is_baseline=baseline,
    )
    typer.echo(json.dumps({"run_id": run["run_id"], "suite": run["suite"], "gates": run["gates"]}, indent=2))


@app.command("list-runs")
def cmd_list_runs(
    campaign: Optional[str] = typer.Option(None),
    data_dir: Optional[Path] = typer.Option(None),
) -> None:
    """List recorded runs in the ledger."""
    ledger, _ = _ctx(data_dir, None)
    typer.echo(json.dumps(ledger.list_runs(campaign=campaign), indent=2))


@app.command()
def compare(
    baseline_id: str = typer.Argument(...),
    candidate_id: str = typer.Argument(...),
    data_dir: Optional[Path] = typer.Option(None),
) -> None:
    """Compare two ledger runs with metric deltas and paired statistics."""
    ledger, _ = _ctx(data_dir, None)
    cmp = ledger.compare_runs(baseline_id, candidate_id)
    if not cmp:
        raise typer.BadParameter("One or both run IDs not found")
    typer.echo(json.dumps(cmp, indent=2))


@app.command("export-report")
def cmd_export_report(
    run_ids: list[str] = typer.Argument(...),
    title: str = typer.Option("FlareLab Experiment Report"),
    fmt: str = typer.Option("markdown", help="markdown or html"),
    out: Optional[Path] = typer.Option(None),
    allow_dirty: bool = typer.Option(False, help="Allow writing output even if leak scanner flags findings"),
    data_dir: Optional[Path] = typer.Option(None),
) -> None:
    """Export sanitized Markdown or HTML report with Headline Quartet and fail-closed leak scan."""
    ledger, _ = _ctx(data_dir, None)
    runs = [r for rid in run_ids if (r := ledger.get_run(rid)) is not None]
    if not runs:
        raise typer.BadParameter("No matching runs found")
    res = export_report(runs, title=title, fmt=fmt, public_sanitize=True)
    if not res["leak_check"]["clean"] and not allow_dirty:
        typer.echo(json.dumps({"error": "Public leak scanner failed", "leak_check": res["leak_check"]}, indent=2), err=True)
        raise typer.Exit(code=1)
    if out:
        out.write_text(res["content"], encoding="utf-8")
        typer.echo(json.dumps({"written": str(out), "leak_check": res["leak_check"]}, indent=2))
    else:
        typer.echo(res["content"])


@surgery_app.command("compress-lora")
def cmd_surgery_compress_lora(
    adapter_path: Path = typer.Argument(..., help="Path to source LoRA directory or .safetensors"),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for compressed BF16 LoRA"),
    rank: int = typer.Option(16, help="Default uniform truncation rank"),
    rank_map: Optional[str] = typer.Option(
        None,
        "--rank-map",
        help="Optional per-projection rank map (e.g. 'wo_b=4,w2=8,wkv=12,wq_a=12,wq_b=16' or JSON)",
    ),
    max_frob: float = typer.Option(0.28, help="Hard ||BA||_F norm cap"),
    pad_to_max_rank: bool = typer.Option(
        False,
        "--pad-to-max-rank",
        help="Zero-pad heterogeneous PARA ranks up to max rank and omit rank_pattern",
    ),
    campaign: str = typer.Option("surgery", help="Campaign name"),
    model_id: str = typer.Option("DeepSeek-V4.1-Flash-1214", help="Base model identifier"),
    data_dir: Optional[Path] = typer.Option(None),
    save: bool = typer.Option(True, help="Persist run into SQLite ledger"),
) -> None:
    """Compress a PEFT or native Flare LoRA via exact thin-QR SVD and write BF16 safetensors."""
    rmap = _parse_rank_map(rank_map)
    res = compress_lora_svd(
        adapter_path,
        out_dir,
        rank=rank,
        rank_map=rmap,
        max_frob=max_frob,
        pad_to_max_rank=pad_to_max_rank,
    )
    if save:
        ledger, _ = _ctx(data_dir, None)
        run = ledger.record_run(
            campaign=campaign,
            suite="surgery_compress_lora",
            title=f"SVD Compress LoRA ({Path(res['out_dir']).name})",
            target={
                "endpoint_alias": "offline",
                "hardware_class": "CPU-Offline",
                "model_id": model_id,
                "core_id": "surgery-svd",
                "vision_enabled": True,
                "reasoning_mode": "n/a",
                "reasoning_effort": "n/a",
            },
            intervention={
                "kind": "surgery_compress_lora",
                "adapter_name": Path(res["out_dir"]).name,
                "lora_scale": 1.0,
                "rank": rank,
                "pad_to_max_rank": pad_to_max_rank,
            },
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["surgery", "svd", "compress"],
        )
        typer.echo(
            json.dumps(
                {
                    "run_id": run["run_id"],
                    "out_dir": res["out_dir"],
                    "summary": res["summary_metrics"],
                    "gates": run["gates"],
                },
                indent=2,
            )
        )
    else:
        typer.echo(json.dumps({"out_dir": res["out_dir"], "summary": res["summary_metrics"]}, indent=2))


@surgery_app.command("merge-loras")
def cmd_surgery_merge_loras(
    adapter_paths: list[Path] = typer.Argument(..., help="Two or more LoRA adapter paths (primary first)"),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for merged BF16 LoRA"),
    weights: Optional[str] = typer.Option(None, help="Comma-separated merge weights matching adapter_paths"),
    target_rank: int = typer.Option(32, help="Merged LoRA truncation rank"),
    oplora_eta: float = typer.Option(0.85, help="OPLoRA primary-subspace protection strength [0..1]"),
    primary_protect_k: Optional[int] = typer.Option(
        None,
        "--primary-protect-k",
        help="Explicit top-k singular directions protected per prior adapter (default: 88% energy)",
    ),
    rho_threshold: float = typer.Option(
        0.0,
        "--rho-threshold",
        help="Minimum subspace interference rho_12 required before applying OPLoRA projection",
    ),
    max_frob: float = typer.Option(0.28, help="Hard ||BA||_F norm cap"),
    campaign: str = typer.Option("surgery", help="Campaign name"),
    model_id: str = typer.Option("DeepSeek-V4.1-Flash-1214", help="Base model identifier"),
    data_dir: Optional[Path] = typer.Option(None),
    save: bool = typer.Option(True, help="Persist run into SQLite ledger"),
) -> None:
    """Merge 2+ LoRAs via matrix-free thin-QR OPLoRA + TSV-M orthogonal subspace projection."""
    if len(adapter_paths) < 2:
        raise typer.BadParameter("Provide at least 2 adapter paths to merge")
    if weights:
        w_list = [float(x.strip()) for x in weights.split(",") if x.strip()]
    else:
        w_list = [1.0] * len(adapter_paths)
    res = merge_loras_orthogonal(
        adapter_paths,
        w_list,
        out_dir,
        target_rank=target_rank,
        oplora_eta=oplora_eta,
        max_frob=max_frob,
        primary_protect_k=primary_protect_k,
        rho_threshold=rho_threshold,
    )
    if save:
        ledger, _ = _ctx(data_dir, None)
        run = ledger.record_run(
            campaign=campaign,
            suite="surgery_merge_loras",
            title=f"Orthogonal LoRA Merge ({Path(res['out_dir']).name})",
            target={
                "endpoint_alias": "offline",
                "hardware_class": "CPU-Offline",
                "model_id": model_id,
                "core_id": "surgery-merge",
                "vision_enabled": True,
                "reasoning_mode": "n/a",
                "reasoning_effort": "n/a",
            },
            intervention={
                "kind": "surgery_merge_loras",
                "adapter_name": Path(res["out_dir"]).name,
                "lora_scale": 1.0,
                "target_rank": target_rank,
                "oplora_eta": oplora_eta,
            },
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["surgery", "merge", "oplora"],
        )
        typer.echo(
            json.dumps(
                {
                    "run_id": run["run_id"],
                    "out_dir": res["out_dir"],
                    "pre_rho_mean": res["pre_rho_mean"],
                    "post_rho_mean": res["post_rho_mean"],
                    "summary": res["summary_metrics"],
                    "gates": run["gates"],
                },
                indent=2,
            )
        )
    else:
        typer.echo(
            json.dumps(
                {
                    "out_dir": res["out_dir"],
                    "pre_rho_mean": res["pre_rho_mean"],
                    "post_rho_mean": res["post_rho_mean"],
                    "summary": res["summary_metrics"],
                },
                indent=2,
            )
        )


@surgery_app.command("diagnose")
def cmd_surgery_diagnose(
    sniper_bank: Path = typer.Argument(..., help="Path to sniper bank JSON file"),
    campaign: str = typer.Option("surgery", help="Campaign name"),
    title: Optional[str] = typer.Option(None, help="Run title"),
    model_id: str = typer.Option("DeepSeek-V4.1-Flash-1214", help="Base model identifier"),
    data_dir: Optional[Path] = typer.Option(None),
    save: bool = typer.Option(True, help="Persist run into SQLite ledger"),
) -> None:
    """Route a Frontier sniper bank JSON into canonical playbook buckets and cheapest Tier S0/S1 recipes."""
    entries = _load_sniper_entries(sniper_bank)
    res = diagnose_sniper_bank(entries)
    if save:
        ledger, _ = _ctx(data_dir, None)
        run = ledger.record_run(
            campaign=campaign,
            suite="surgery_diagnose",
            title=title or f"Sniper Bank Diagnosis ({sniper_bank.stem})",
            target={
                "endpoint_alias": "offline",
                "hardware_class": "CPU-Offline",
                "model_id": model_id,
                "core_id": "surgery-diagnose",
                "vision_enabled": True,
                "reasoning_mode": "n/a",
                "reasoning_effort": "n/a",
            },
            intervention={"kind": "surgery_diagnose", "adapter_name": sniper_bank.stem, "lora_scale": 0.0},
            summary_metrics=res["summary_metrics"],
            artifacts=res["artifacts"],
            tags=["surgery", "sniper-bank", "diagnose"],
        )
        typer.echo(
            json.dumps(
                {
                    "run_id": run["run_id"],
                    "bucket_counts": res["bucket_counts"],
                    "recommended_plan": res["recommended_plan"],
                },
                indent=2,
            )
        )
    else:
        typer.echo(
            json.dumps(
                {
                    "bucket_counts": res["bucket_counts"],
                    "recommended_plan": res["recommended_plan"],
                    "routed_entries": res["routed_entries"],
                },
                indent=2,
            )
        )
