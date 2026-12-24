"""One-click report exporter with Mandatory Headline Quartet & strict public leak scanner."""

from __future__ import annotations

import html
import re
from typing import Any

# Symmetric patterns that must never leak into external public reports
LAN_DOMAIN_RE = re.compile(r"\b[a-z0-9-]+\.lan\b", re.IGNORECASE)
PRIVATE_IP_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)
LOCAL_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[a-zA-Z0-9._-]+(?:/|\b)")
LOCAL_SRV_PATH_RE = re.compile(r"/srv/[a-zA-Z0-9._-]+/")
BEARER_SECRET_RE = re.compile(r"Bearer\s+[A-Za-z0-9_\-.]{16,}")
API_KEY_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{20,}|gh[pou]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b"
)

PUBLIC_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("lan_domain", LAN_DOMAIN_RE),
    ("private_ip", PRIVATE_IP_RE),
    ("local_home_path", LOCAL_HOME_PATH_RE),
    ("local_srv_path", LOCAL_SRV_PATH_RE),
    ("bearer_secret", BEARER_SECRET_RE),
    ("api_key_token", API_KEY_TOKEN_RE),
]


def scan_public_hygiene(text: str) -> dict[str, Any]:
    """Scan generated report text for any environment-specific leaks or secrets."""
    findings: list[str] = []
    for label, pat in PUBLIC_LEAK_PATTERNS:
        for m in pat.finditer(text):
            findings.append(f"{label}: '{m.group(0)[:48]}'")
            if len(findings) >= 25:
                break
    return {"clean": len(findings) == 0, "findings": findings}


def _sanitize_text(text: str) -> str:
    cleaned = text
    cleaned = BEARER_SECRET_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = API_KEY_TOKEN_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = LOCAL_HOME_PATH_RE.sub(lambda m: "~/" if m.group(0).endswith("/") else "~", cleaned)
    cleaned = LOCAL_SRV_PATH_RE.sub("/data/", cleaned)
    cleaned = LAN_DOMAIN_RE.sub("local-host", cleaned)
    cleaned = PRIVATE_IP_RE.sub("127.0.0.1", cleaned)
    return cleaned


def build_headline_quartet(runs: list[dict[str, Any]]) -> dict[str, str]:
    """Assemble the 4-part Mandatory First-Viewport Headline Quartet from selected runs."""
    prefills: list[str] = []
    decodes: list[str] = []
    kv_notes: list[str] = []
    qualities: list[str] = []

    for r in runs:
        m = r.get("summary_metrics") or {}
        t = r.get("target") or {}
        arts = r.get("artifacts") or {}

        if m.get("prefill_300k_code"):
            prefills.append(f"{r['title']}: 300k Code cold prefill {m['prefill_300k_code']} tok/s")
        rel = arts.get("release_offload") or {}
        for nv in rel.get("cold_restart_nvme") or []:
            prefills.append(
                f"Cold-restart NVMe ({nv.get('label', 'prefix')}): {nv.get('ttft_ms')} ms TTFT ({nv.get('cache_hit_pct')}% hit, {nv.get('crc_errors', 0)} CRC)"
            )

        c1_c = m.get("decode_c1_code")
        c1_p = m.get("decode_c1_prose")
        c4_c = m.get("decode_c4_agg_code")
        c4_p = m.get("decode_c4_agg_prose")
        if any(v is not None for v in (c1_c, c1_p, c4_c, c4_p)):
            decodes.append(
                f"{r['title']}: C=1 Code {c1_c or 'n/a'} / Prose {c1_p or 'n/a'} tok/s; "
                f"C>1 Agg Code {c4_c or 'n/a'} / Prose {c4_p or 'n/a'} tok/s"
            )

        if m.get("live_gpu_kv_tokens"):
            kv_notes.append(f"Live GPU KV: {m['live_gpu_kv_tokens']:,} tokens")
        if m.get("host_ram_kv_gib"):
            kv_notes.append(f"Host RAM KV: {m['host_ram_kv_gib']} GiB")
        if m.get("nvme_kv_gib"):
            kv_notes.append(f"NVMe Persistent KV: {m['nvme_kv_gib']} GiB")

        q_bits = [
            f"Reasoning={t.get('reasoning_mode', 'thinking')}/{t.get('reasoning_effort', 'high')}",
            f"Vision={'ON' if t.get('vision_enabled', True) else 'OFF'}",
            f"Gates={'PASS' if r['gates']['overall_pass'] else 'FAIL'} ({r['gates']['passed_count']}/{len(r['gates']['checks'])})",
        ]
        if m.get("anchor_kl_fwd_mean") is not None:
            q_bits.append(f"Anchor KL={m['anchor_kl_fwd_mean']:.5f} nats")
        if m.get("cjk_count") is not None:
            q_bits.append(f"CJK={m['cjk_count']}")
        qualities.append(f"{r['title']}: " + ", ".join(q_bits))

    return {
        "prefill_summary": " | ".join(prefills) or "Pending cold/warm prefill sweep in selected runs",
        "decode_summary": " | ".join(decodes) or "Pending Code & Prose C=1 / C>1 decode sweep in selected runs",
        "kv_tiers_summary": " | ".join(kv_notes) or "GPU All-VRAM + Host RAM + NVMe tiers (see run hardware config)",
        "quality_reasoning_summary": " | ".join(qualities) or "No runs selected",
    }


def export_report(
    runs: list[dict[str, Any]],
    *,
    title: str = "FlareLab Experiment Report",
    fmt: str = "markdown",
    public_sanitize: bool = True,
) -> dict[str, Any]:
    """Generate a Markdown or standalone HTML report + leak-scanner verdict over BOTH content and quartet."""
    quartet = build_headline_quartet(runs)
    if public_sanitize:
        title = _sanitize_text(title)
        quartet = {k: _sanitize_text(v) for k, v in quartet.items()}

    lines: list[str] = [
        f"# {title}",
        "",
        "## Executive Headline Quartet",
        "",
        f"- **Prefill:** {quartet['prefill_summary']}",
        f"- **Decode (C=1 & C>1, Code / Prose):** {quartet['decode_summary']}",
        f"- **Live KV Cache Tiers:** {quartet['kv_tiers_summary']}",
        f"- **Quality, Gates & Reasoning Level:** {quartet['quality_reasoning_summary']}",
        "",
        "## Verified Run Matrix",
        "",
        "| Run | Hardware | Model | Intervention | Reasoning | Vision | Gate Verdict | Key Metrics |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        t = r.get("target") or {}
        iv = r.get("intervention") or {}
        m = r.get("summary_metrics") or {}
        top_m = ", ".join(f"`{k}={v}`" for k, v in list(m.items())[:5])
        verdict = "PASS" if r["gates"]["overall_pass"] else f"FAIL ({r['gates']['failed_count']})"
        lines.append(
            f"| {r['title']} | {t.get('hardware_class', 'unknown')} | {t.get('model_id', '')} | "
            f"{iv.get('kind', '')} ({iv.get('adapter_name', '')} @ {iv.get('lora_scale', 0.0)}) | "
            f"{t.get('reasoning_mode', 'thinking')}/{t.get('reasoning_effort', 'high')} | "
            f"{'ON' if t.get('vision_enabled', True) else 'OFF'} | **{verdict}** | {top_m} |"
        )

    lines.extend(["", "## Hard Gate Breakdown", ""])
    for r in runs:
        lines.append(f"### {r['title']} (`{r['run_id']}`)")
        lines.append("")
        lines.append("| Gate | Status | Measured | Threshold | Note |")
        lines.append("|---|---|---|---|---|")
        for c in r["gates"]["checks"]:
            lines.append(
                f"| `{c['name']}` | **{str(c['status']).upper()}** | `{c['measured']}` {c.get('unit', '')} | `{c['threshold']}` | {c.get('note', '')} |"
            )
        lines.append("")

    md_text = "\n".join(lines)
    if public_sanitize:
        md_text = _sanitize_text(md_text)

    if fmt == "html":
        content = _render_standalone_html(title, quartet, runs, md_text)
        if public_sanitize:
            content = _sanitize_text(content)
    else:
        content = md_text

    # Scan BOTH content and quartet so the clean badge covers every returned field
    scan_blob = content + "\n" + "\n".join(quartet.values())
    leak_check = scan_public_hygiene(scan_blob)
    return {
        "format": fmt,
        "content": content,
        "leak_check": leak_check,
        "headline_quartet": quartet,
    }


def _render_standalone_html(
    title: str,
    quartet: dict[str, str],
    runs: list[dict[str, Any]],
    markdown_source: str,
) -> str:
    cards = [
        ("Prefill", quartet["prefill_summary"]),
        ("Decode (C=1 & C>1, Code / Prose)", quartet["decode_summary"]),
        ("Live KV Cache Tiers", quartet["kv_tiers_summary"]),
        ("Quality & Reasoning Level", quartet["quality_reasoning_summary"]),
    ]
    cards_html = "\n".join(
        f'<div class="card"><div class="label">{html.escape(k)}</div><div class="val">{html.escape(v)}</div></div>'
        for k, v in cards
    )
    rows_html = "\n".join(
        f"<tr><td>{html.escape(r['title'])}</td><td>{html.escape(r['target'].get('hardware_class', ''))}</td>"
        f"<td>{html.escape(r['intervention'].get('adapter_name') or r['intervention'].get('kind', ''))}</td>"
        f"<td class=\"{'pass' if r['gates']['overall_pass'] else 'fail'}\">{'PASS' if r['gates']['overall_pass'] else 'FAIL'}</td></tr>"
        for r in runs
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:32px;line-height:1.5}}
.wrap{{max-width:1100px;margin:0 auto}}
h1{{color:#f8fafc;margin-bottom:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin:20px 0}}
.card{{background:#111c33;border:1px solid #1e293b;border-radius:10px;padding:16px}}
.label{{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#38bdf8;margin-bottom:6px}}
.val{{font-size:14px;color:#f1f5f9}}
table{{width:100%;border-collapse:collapse;margin:20px 0;background:#111c33;border-radius:8px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid #1e293b;text-align:left;font-size:14px}}
th{{background:#0f172a;color:#94a3b8}}
.pass{{color:#34d399;font-weight:700}}.fail{{color:#fb7185;font-weight:700}}
pre{{background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:16px;overflow-x:auto;font-size:12px;color:#cbd5e1}}
</style></head><body><div class="wrap">
<h1>{html.escape(title)}</h1>
<div class="grid">{cards_html}</div>
<table><thead><tr><th>Run</th><th>Hardware</th><th>Intervention</th><th>Verdict</th></tr></thead><tbody>{rows_html}</tbody></table>
<h2>Full Markdown Receipt</h2>
<pre>{html.escape(markdown_source)}</pre>
</div></body></html>
"""
