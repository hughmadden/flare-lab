# FlareLab

**API-first ML instrumentation platform, reproducible run ledger, and 2D web dashboard for Flare/Helios.**

FlareLab replaces ad-hoc evaluation scripts and speculative 3D visualisations with a strongly instrumented, agent-driven scientific experimentation plane and truthful 2D browser visualisations (0 B local GPU VRAM).

## What FlareLab Unifies

- **Hot-Loaded Weight Overlays & Sockets:** Multi-slot GPU LoRAs (`global` + `span_lora`), multi-profile 4-stream steering (`untrusted_only` / `trusted_only`), MoE router logit bias (`P=8 × 40 × 384`), CPU Shadow Engram overlays (`L1`/`L14`), and Lexotomy — all verified for `0-ULP` idle parity and slot-independent prefix-cache isolation.
- **Distribution Fidelity & Calibration:** Single-pass teacher-forced Forward/Reverse KL, JSD, exact full-vocab rank displacement, domain ΔNLL, top-1/top-5 flip inspection, zero-token Decision Raw vs. PMI accuracy, ECE reliability diagrams, and `<think>` vs. answer entropy/length distributions.
- **Weight Surgery & Layer Diagnostics:** Sub-second static LoRA SVD inspection (`||ΔW||_F / ||W||_F`, `eRank`, singular-value scree, saturation guards), `L0..39` hidden-state drift (`||Δh||/||h||`, cosine, RMS), Gram-Schmidt `NXDirection` orthogonalization, MoE router drift, and closed-form **Contrastive Covariance Filtering (`CCF`)**.
- **DSF++ 4-Tier TDD-for-LLMs Canary Pyramid:** Fast Tier 0 target + 5 Always-On Guardrail Canaries, Tier 1 unseen siblings, Tier 2 `sealed_holdout` + TC-01 WARMIND×Prompt-Injection 2×2 role-swap matrix (Text / Tool / Vision-OCR), localized-retune contamination gates (`≤ 5%`), and differential Frontier Sniper Bank tracking.
- **Causal Attribution:** 2D `FULL` Activation Patching (`Causal Swap`), Base-vs-LoRA Differential Logit Attribution (`DLA`), 2D Logit Lens, Matched-Norm Random Knockout (`N >= 8` orthogonal controls), and Held-Out Steering `ROC-AUC` / `Cohen's d`.
- **Serving, Realistic Concurrency & Speculative Pareto:** 3-axis Pareto curves (`Target Gain` vs. `Anchor KL` vs. `DSpark/DFlash2 τ`), per-depth acceptance survival `p_accept(k=1..7)`, realistic `300k + 4k/16k` Code & Prose `C=1 / C=4 / C=8` matrices, Cold-Restart NVMe reload, Zero-Tax RAM+NVMe offload, Non-Blocking `300k` prefill, Vision ALWAYS ON (`56/56`), and `ds41-1214-unified-v3.1` security gates.

## Quick Start

```bash
# Backend + CLI
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
python3 -m pytest tests

# Frontend (Vite + TypeScript + Apache ECharts)
cd frontend && npm install && npm run build && cd ..

# Run server (serves API + static SPA)
# Copy configs/targets.unified-baseline.example.yaml to a local targets.yaml first
FLARE_LAB_DATA_DIR=/path/to/data FLARE_LAB_TARGETS=/path/to/targets.yaml \
  flare-lab serve --host 127.0.0.1 --port 8020
```

## Unified Baseline Target Profiles (`unified-flare-20261226`)

See [configs/targets.unified-baseline.example.yaml](configs/targets.unified-baseline.example.yaml) for ready-to-adapt loopback target templates covering `sm89-tp8-unified` (`8x-4090D-SM89-TP8`), `sm121-tp4-unified` (`4x-GB10-SM121-TP4`), and `sm120-tp4-unified` (`4x-Blackwell-SM120-TP4`) with Vision ALWAYS ON, separate `FLARE_API_KEY` / `FLARE_ADMIN_API_KEY` env-var auth, and dedicated `admin_base_url` ports compatible with Signed Inference QoS v1 (`--qos-verifier-file` + separated loopback `--admin-bind`).

## Security & Privacy Model

- Flare admin and serving bearer keys are read from runtime env vars or protected key files referenced in your local `targets.yaml` — never committed to Git, stored in SQLite, or returned to browser clients.
- Raw traces and ledgers stay in your local `FLARE_LAB_DATA_DIR`. The built-in report exporter runs a strict public hygiene leak scanner before producing shareable Markdown or HTML reports.

## Architecture & API Contract

See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for the complete REST, WebSocket, CLI, and MCP schemas.
