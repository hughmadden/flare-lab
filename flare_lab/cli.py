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
from .runners.weight_audit import inspect_lora_safetensors
from .server import create_app

app = typer.Typer(name="flare-lab", help="API-first ML instrumentation CLI for Flare/Helios.")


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
