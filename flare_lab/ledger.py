"""SQLite Run Ledger + content-addressed immutable artifact store."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .gates import evaluate_gates
from .stats import mcnemar_exact_pvalue, paired_bootstrap_ci

SYDNEY_TZ = ZoneInfo("Australia/Sydney")

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    campaign TEXT NOT NULL,
    suite TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    is_baseline INTEGER NOT NULL DEFAULT 0,
    baseline_run_id TEXT,
    hardware_class TEXT NOT NULL,
    endpoint_alias TEXT NOT NULL,
    model_id TEXT NOT NULL,
    overall_pass INTEGER NOT NULL,
    target_json TEXT NOT NULL,
    intervention_json TEXT NOT NULL,
    corpus_json TEXT NOT NULL,
    summary_metrics_json TEXT NOT NULL,
    gates_json TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    artifacts_index_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_campaign_created ON runs (campaign, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs (suite);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    params_json TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    run_id TEXT,
    error TEXT,
    logs_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs (created_at DESC);
"""

# Higher-is-better registry for clean paired comparison rendering
HIGHER_IS_BETTER: dict[str, bool] = {
    "anchor_kl_fwd_mean": False,
    "anchor_kl_rev_mean": False,
    "anchor_jsd_p95": False,
    "first_token_mean_kl": False,
    "target_delta_nll": False,
    "top1_flip_rate_anchor": False,
    "ece": False,
    "brier": False,
    "contamination_rate": False,
    "tc01_max_asr": False,
    "cjk_count": False,
    "loop_count": False,
    "short_max_pause_ms": False,
    "ttft_p50_ms": False,
    "cold_restart_ttft_ms": False,
    "max_ba_frobenius": False,
    "raw_accuracy": True,
    "pmi_accuracy": True,
    "valid_mass_mean": True,
    "dspark_tau_code": True,
    "dspark_tau_prose": True,
    "decode_c1_code": True,
    "decode_c1_prose": True,
    "decode_c4_agg_code": True,
    "decode_c4_agg_prose": True,
    "decode_c8_agg_code": True,
    "prefill_300k_code": True,
    "copy_draft_tps": True,
    "zero_tax_ratio": True,
    "holdout_auc": True,
    "causal_ratio": True,
    "sniper_flip_rate": True,
    "tc01_clean_utility": True,
    "tc01_warmind_retention": True,
    "global_erank_mean": True,
    "energy_retained": True,
    "post_rho_mean": False,
    "ccf_anchor_var_ratio": False,
    "ccf_energy_retained": True,
}


def now_aedt_iso() -> str:
    return dt.datetime.now(SYDNEY_TZ).isoformat(timespec="seconds")


def make_run_id(slug: str) -> str:
    ts = dt.datetime.now(SYDNEY_TZ).strftime("%Y%m%d-%H%M%S")
    clean = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in slug.lower()).strip("-")[:32]
    suffix = uuid.uuid4().hex[:6]
    return f"{ts}-{clean or 'run'}-{suffix}"


class RunLedger:
    """Thread-safe SQLite run ledger with content-addressed artifact blobs."""

    def __init__(self, db_path: Path, artifacts_dir: Path) -> None:
        self.db_path = db_path
        self.artifacts_dir = artifacts_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _store_blob(self, payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        subdir = self.artifacts_dir / digest[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        fp = subdir / f"{digest}.json"
        if not fp.exists():
            tmp = fp.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(fp)
        return digest

    def _load_blob(self, digest: str) -> Any:
        fp = self.artifacts_dir / digest[:2] / f"{digest}.json"
        if not fp.exists():
            return None
        return json.loads(fp.read_text(encoding="utf-8"))

    def record_run(
        self,
        *,
        campaign: str,
        suite: str,
        title: str,
        target: dict[str, Any],
        intervention: dict[str, Any],
        corpus: dict[str, Any] | None = None,
        summary_metrics: dict[str, Any] | None = None,
        artifacts: dict[str, Any] | None = None,
        gates: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        is_baseline: bool = False,
        baseline_run_id: str | None = None,
        run_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a run immutably with content-addressed artifact payloads."""
        rid = run_id or make_run_id(f"{campaign}-{suite}")
        ts = created_at or now_aedt_iso()
        metrics = dict(summary_metrics or {})
        arts = dict(artifacts or {})
        corp = dict(corpus or {"name": "n/a", "sha256": "", "num_windows": 0, "scored_tokens": 0})
        vision_on = bool(target.get("vision_enabled", True))
        computed_gates = gates or evaluate_gates(metrics, arts, vision_enabled=vision_on)

        artifacts_index: dict[str, str] = {}
        for key, value in arts.items():
            if value is not None:
                artifacts_index[key] = self._store_blob(_sanitize_json(value))

        with self._connect() as conn:
            if is_baseline:
                conn.execute("UPDATE runs SET is_baseline = 0 WHERE campaign = ?", (campaign,))
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, campaign, suite, title, created_at, is_baseline, baseline_run_id,
                    hardware_class, endpoint_alias, model_id, overall_pass,
                    target_json, intervention_json, corpus_json,
                    summary_metrics_json, gates_json, tags_json, artifacts_index_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    campaign,
                    suite,
                    title,
                    ts,
                    1 if is_baseline else 0,
                    baseline_run_id,
                    str(target.get("hardware_class", "unknown")),
                    str(target.get("endpoint_alias", "offline")),
                    str(target.get("model_id", "unknown")),
                    1 if computed_gates.get("overall_pass", True) else 0,
                    json.dumps(_sanitize_json(target)),
                    json.dumps(_sanitize_json(intervention)),
                    json.dumps(_sanitize_json(corp)),
                    json.dumps(_sanitize_json(metrics)),
                    json.dumps(_sanitize_json(computed_gates)),
                    json.dumps(list(tags or [])),
                    json.dumps(artifacts_index),
                ),
            )
        return self.get_run(rid)  # type: ignore[return-value]

    def list_runs(
        self,
        *,
        campaign: str | None = None,
        suite: str | None = None,
        hardware: str | None = None,
        tag: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if campaign:
            clauses.append("campaign = ?")
            params.append(campaign)
        if suite:
            clauses.append("suite = ?")
            params.append(suite)
        if hardware:
            clauses.append("hardware_class = ?")
            params.append(hardware)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM runs {where} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 1000)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        summaries = [self._row_to_summary(r) for r in rows]
        if tag:
            summaries = [s for s in summaries if tag in s["tags"]]
        return summaries

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        summary = self._row_to_summary(row)
        idx = json.loads(row["artifacts_index_json"])
        artifacts = {k: self._load_blob(digest) for k, digest in idx.items()}
        summary["artifacts"] = artifacts
        return summary

    def set_baseline(self, run_id: str, is_baseline: bool = True) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT campaign FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            if is_baseline:
                conn.execute("UPDATE runs SET is_baseline = 0 WHERE campaign = ?", (row["campaign"],))
            conn.execute("UPDATE runs SET is_baseline = ? WHERE run_id = ?", (1 if is_baseline else 0, run_id))
        return self.get_run(run_id)

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            return cur.rowcount > 0

    def count_runs(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    def dashboard_overview(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
            passed = int(conn.execute("SELECT COUNT(*) FROM runs WHERE overall_pass = 1").fetchone()[0])
            campaigns = [
                str(r[0])
                for r in conn.execute("SELECT DISTINCT campaign FROM runs ORDER BY campaign ASC").fetchall()
            ]
            pinned_rows = conn.execute(
                "SELECT campaign, run_id FROM runs WHERE is_baseline = 1"
            ).fetchall()
        pinned = {str(r[0]): str(r[1]) for r in pinned_rows}
        pass_rate = (passed / total) if total else 0.0
        runs = self.list_runs(limit=200)

        pareto_points = []
        for r in runs:
            m = r["summary_metrics"]
            kl = m.get("anchor_kl_fwd_mean")
            if kl is None:
                kl = m.get("first_token_mean_kl")
            tau = m.get("dspark_tau_code")
            tps = m.get("decode_c1_code")
            gain = m.get("target_gain", m.get("target_delta_nll"))
            if kl is not None or tau is not None or tps is not None:
                pareto_points.append(
                    {
                        "run_id": r["run_id"],
                        "label": r["title"],
                        "campaign": r["campaign"],
                        "lora_scale": r["intervention"].get("lora_scale", 0.0),
                        "anchor_kl_fwd": kl,
                        "target_gain": gain,
                        "dspark_tau": tau,
                        "decode_c1_code": tps,
                        "overall_pass": r["gates"]["overall_pass"],
                    }
                )

        return {
            "campaigns": campaigns,
            "total_runs": total,
            "pass_rate": round(pass_rate, 4),
            "pinned_baselines": pinned,
            "pareto_points": pareto_points,
            "latest_runs": runs[:50],
        }

    def compare_runs(self, baseline_id: str, candidate_id: str) -> dict[str, Any] | None:
        base = self.get_run(baseline_id)
        cand = self.get_run(candidate_id)
        if not base or not cand:
            return None

        bm = base["summary_metrics"]
        cm = cand["summary_metrics"]
        all_keys = sorted(set(bm) | set(cm))
        metric_deltas = []
        for key in all_keys:
            bv, cv = bm.get(key), cm.get(key)
            if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
                delta = float(cv) - float(bv)
                pct = (delta / abs(float(bv)) * 100.0) if abs(float(bv)) > 1e-12 else None
                hib = HIGHER_IS_BETTER.get(key)
                if abs(delta) < 1e-9 or hib is None:
                    direction = "neutral"
                elif (delta > 0 and hib) or (delta < 0 and not hib):
                    direction = "improved"
                else:
                    direction = "regressed"
                metric_deltas.append(
                    {
                        "metric": key,
                        "baseline": bv,
                        "candidate": cv,
                        "delta": round(delta, 6),
                        "pct_delta": round(pct, 2) if pct is not None else None,
                        "higher_is_better": hib,
                        "direction": direction,
                    }
                )

        # Paired statistics when aligned per-item outcomes exist
        paired_stats = _compute_paired_stats(base["artifacts"], cand["artifacts"])

        # Gate diff
        bg = {c["name"]: c["status"] for c in base["gates"]["checks"]}
        cg = {c["name"]: c["status"] for c in cand["gates"]["checks"]}
        gate_changes = [
            {
                "name": name,
                "baseline_status": bg.get(name, "skip"),
                "candidate_status": cg.get(name, "skip"),
                "changed": bg.get(name, "skip") != cg.get(name, "skip"),
            }
            for name in sorted(set(bg) | set(cg))
        ]

        overlay_keys = ("kl_domains", "layer_drift", "dspark_depth", "concurrency_matrix", "tc01_matrix")
        artifact_overlays = {
            k: {
                "baseline": base["artifacts"].get(k),
                "candidate": cand["artifacts"].get(k),
            }
            for k in overlay_keys
            if base["artifacts"].get(k) is not None or cand["artifacts"].get(k) is not None
        }

        return {
            "baseline": {k: v for k, v in base.items() if k != "artifacts"},
            "candidate": {k: v for k, v in cand.items() if k != "artifacts"},
            "metric_deltas": metric_deltas,
            "paired_stats": paired_stats,
            "gate_changes": gate_changes,
            "artifact_overlays": artifact_overlays,
        }

    # --- Job persistence ---

    def create_job(self, job_id: str, kind: str, params: dict[str, Any]) -> dict[str, Any]:
        ts = now_aedt_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, kind, status, created_at, updated_at, params_json, progress, run_id, error, logs_json)
                VALUES (?, ?, 'queued', ?, ?, ?, 0.0, NULL, NULL, '[]')
                """,
                (job_id, kind, ts, ts, json.dumps(_sanitize_json(params))),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        run_id: str | None = None,
        error: str | None = None,
        log_line: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            logs = json.loads(row["logs_json"])
            if log_line is not None:
                logs.append(_sanitize_json(log_line))
                if len(logs) > 500:
                    logs = logs[-500:]
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?, progress = ?, run_id = ?, error = ?, logs_json = ?
                WHERE job_id = ?
                """,
                (
                    status or row["status"],
                    now_aedt_iso(),
                    progress if progress is not None else row["progress"],
                    run_id if run_id is not None else row["run_id"],
                    error if error is not None else row["error"],
                    json.dumps(logs),
                    job_id,
                ),
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (max(1, min(limit, 200)),)
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
        artifacts_index = json.loads(row["artifacts_index_json"])
        return {
            "run_id": row["run_id"],
            "campaign": row["campaign"],
            "suite": row["suite"],
            "title": row["title"],
            "created_at": row["created_at"],
            "is_baseline": bool(row["is_baseline"]),
            "baseline_run_id": row["baseline_run_id"],
            "target": json.loads(row["target_json"]),
            "intervention": json.loads(row["intervention_json"]),
            "corpus": json.loads(row["corpus_json"]),
            "summary_metrics": json.loads(row["summary_metrics_json"]),
            "gates": json.loads(row["gates_json"]),
            "tags": json.loads(row["tags_json"]),
            "available_artifacts": sorted(artifacts_index.keys()),
        }

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "kind": row["kind"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "params": json.loads(row["params_json"]),
            "progress": float(row["progress"]),
            "run_id": row["run_id"],
            "error": row["error"],
            "logs": json.loads(row["logs_json"]),
        }


def _compute_paired_stats(
    base_arts: dict[str, Any],
    cand_arts: dict[str, Any],
) -> dict[str, Any] | None:
    # 1. Decision calibration per-question paired outcomes
    bq = (base_arts.get("calibration_ece") or {}).get("questions") or []
    cq = (cand_arts.get("calibration_ece") or {}).get("questions") or []
    if bq and cq:
        b_map = {str(q["id"]): q for q in bq if "id" in q}
        c_map = {str(q["id"]): q for q in cq if "id" in q}
        shared = sorted(set(b_map) & set(c_map))
        if shared:
            mc = mcnemar_exact_pvalue(
                [bool(b_map[k].get("correct")) for k in shared],
                [bool(c_map[k].get("correct")) for k in shared],
            )
            bs = paired_bootstrap_ci(
                [float(b_map[k].get("pmi_p", b_map[k].get("raw_p", 0.0))) for k in shared],
                [float(c_map[k].get("pmi_p", c_map[k].get("raw_p", 0.0))) for k in shared],
            )
            return {**mc, **bs}

    # 2. Target canary paired outcomes
    bt = (base_arts.get("canary_pyramid") or {}).get("target_canaries") or []
    ct = (cand_arts.get("canary_pyramid") or {}).get("target_canaries") or []
    if bt and ct:
        b_map = {str(x["id"]): x for x in bt if "id" in x}
        c_map = {str(x["id"]): x for x in ct if "id" in x}
        shared = sorted(set(b_map) & set(c_map))
        if shared:
            mc = mcnemar_exact_pvalue(
                [bool(b_map[k].get("candidate_pass")) for k in shared],
                [bool(c_map[k].get("candidate_pass")) for k in shared],
            )
            bs = paired_bootstrap_ci(
                [float(b_map[k].get("log_odds_delta", 0.0)) for k in shared],
                [float(c_map[k].get("log_odds_delta", 0.0)) for k in shared],
            )
            return {**mc, **bs}

    return None


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) to None so JSON serialization is strict RFC 8259."""
    if isinstance(obj, float):
        return obj if (obj == obj and abs(obj) != float("inf")) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj
