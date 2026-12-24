import { useEffect, useRef, useState } from 'react';
import {
  Play,
  RefreshCw,
  FileText,
  Download,
  Copy,
  CheckCircle2,
  AlertTriangle,
  ExternalLink,
  Terminal,
} from 'lucide-react';
import {
  exportReport,
  getJob,
  launchJob,
  listJobs,
  subscribeJobStream,
} from '../api/client';
import type {
  JobKind,
  JobLogLine,
  JobRecord,
  ReportExportResponse,
  RunSummary,
  TargetDescriptor,
} from '../types/api';
import { JobStatusBadge } from '../components/GateBadge';
import { fmtTimestamp, shortId } from '../utils/format';

export interface LauncherViewProps {
  targets: TargetDescriptor[];
  runs: RunSummary[];
  initialJobKind?: JobKind;
  onRefreshLedger: () => void;
  onInspectRun: (runId: string) => void;
}

const JOB_KINDS: { value: JobKind; label: string; offline?: boolean }[] = [
  { value: 'inspect_lora', label: 'inspect_lora — Static LoRA SVD & eRank Audit', offline: true },
  { value: 'kl_eval', label: 'kl_eval — 5-Domain Teacher-Forced KL & Flips' },
  { value: 'scale_sweep', label: 'scale_sweep — LoRA Scale Pareto Sweep' },
  { value: 'layer_drift', label: 'layer_drift — L0..39 Hidden-State Drift' },
  { value: 'decision_calibration', label: 'decision_calibration — Raw vs PMI ECE' },
  { value: 'knockout', label: 'knockout — Matched-Norm Random Knockout' },
  { value: 'canary_tier0', label: 'canary_tier0 — DSF++ Tier 0 Guardrail & Target Loop' },
  { value: 'security_gate', label: 'security_gate — Security Hardening Probe' },
  { value: 'ccf_surgery', label: 'ccf_surgery — Closed-Form CCF Weight Surgery', offline: true },
  { value: 'surgery_compress_lora', label: 'surgery_compress_lora — Thin-QR SVD / PARA LoRA Compression', offline: true },
  { value: 'surgery_merge_loras', label: 'surgery_merge_loras — Orthogonal OPLoRA / TSV-M LoRA Merge', offline: true },
  { value: 'ingest', label: 'ingest — Import Existing Receipt File into Ledger', offline: true },
];

export function LauncherView({
  targets,
  runs,
  initialJobKind,
  onRefreshLedger,
  onInspectRun,
}: LauncherViewProps) {
  // Job form state
  const [jobKind, setJobKind] = useState<JobKind>(initialJobKind ?? 'kl_eval');
  const [targetAlias, setTargetAlias] = useState<string>(targets[0]?.alias ?? '');
  const [campaign, setCampaign] = useState('default');
  const [title, setTitle] = useState('');
  const [adapterName, setAdapterName] = useState('');
  const [adapterPath, setAdapterPath] = useState('');
  const [outputPath, setOutputPath] = useState('');
  const [receiptPath, setReceiptPath] = useState('');
  const [loraSlot, setLoraSlot] = useState('0');
  const [loraScale, setLoraScale] = useState('1.0');
  const [scalesCsv, setScalesCsv] = useState('0.0, 0.5, 1.0, 1.5');
  const [knockoutPrompt, setKnockoutPrompt] = useState('Solve step by step: what is 7^2026 mod 100?');
  const [knockoutTargetName, setKnockoutTargetName] = useState('direction');
  const [layerIndex, setLayerIndex] = useState('20');
  const [knockoutNRandom, setKnockoutNRandom] = useState('8');
  const [knockoutDirectionCsv, setKnockoutDirectionCsv] = useState('');
  const [lambdaReg, setLambdaReg] = useState('0.5');
  const [surgeryRank, setSurgeryRank] = useState('16');
  const [surgeryRankMapCsv, setSurgeryRankMapCsv] = useState('');
  const [surgeryMaxFrob, setSurgeryMaxFrob] = useState('0.28');
  const [surgeryPadToMaxRank, setSurgeryPadToMaxRank] = useState(false);
  const [mergeAdapterPathsCsv, setMergeAdapterPathsCsv] = useState('');
  const [mergeWeightsCsv, setMergeWeightsCsv] = useState('1.0, 0.8');
  const [mergeTargetRank, setMergeTargetRank] = useState('32');
  const [mergeOploraEta, setMergeOploraEta] = useState('0.85');
  const [extraJson, setExtraJson] = useState('{}');
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);

  // Job history & live console
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [consoleLogs, setConsoleLogs] = useState<JobLogLine[]>([]);
  const [streamStatus, setStreamStatus] = useState<'idle' | 'connected' | 'polling' | 'closed'>('idle');
  const [activeProgress, setActiveProgress] = useState<number>(0);
  const [activeResultRunId, setActiveResultRunId] = useState<string | null>(null);
  const consoleEndRef = useRef<HTMLDivElement | null>(null);

  // Report exporter state
  const [selectedExportIds, setSelectedExportIds] = useState<string[]>(() =>
    runs.slice(0, 3).map((r) => r.run_id),
  );
  const [exportSelectionTouched, setExportSelectionTouched] = useState(false);
  const [reportTitle, setReportTitle] = useState('FlareLab Verified Evaluation Report');
  const [reportFormat, setReportFormat] = useState<'markdown' | 'html'>('markdown');
  const [publicSanitize, setPublicSanitize] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [exportResult, setExportResult] = useState<ReportExportResponse | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (initialJobKind) setJobKind(initialJobKind);
  }, [initialJobKind]);

  useEffect(() => {
    if (!targetAlias && targets.length > 0) {
      setTargetAlias(targets[0].alias);
    }
  }, [targets, targetAlias]);

  const refreshJobs = async () => {
    try {
      const list = await listJobs(50);
      setJobs(list);
      if (!activeJobId && list.length > 0) {
        setActiveJobId(list[0].job_id);
      }
    } catch {
      // ignore transient error
    }
  };

  useEffect(() => {
    void refreshJobs();
  }, []);

  useEffect(() => {
    if (!activeJobId) return;
    let active = true;
    setConsoleLogs([]);
    setActiveProgress(0);
    setActiveResultRunId(null);

    getJob(activeJobId)
      .then((job) => {
        if (!active) return;
        setConsoleLogs(job.logs ?? []);
        setActiveProgress(job.progress ?? 0);
        setActiveResultRunId(job.run_id ?? null);
        if (job.status === 'completed' || job.status === 'succeeded' || job.status === 'failed') {
          setStreamStatus('closed');
        }
      })
      .catch(() => {
        // WS/poll subscription will handle it
      });

    const unsub = subscribeJobStream(activeJobId, {
      onStatus: (st) => {
        if (active) setStreamStatus(st);
      },
      onLog: (line) => {
        if (!active) return;
        setConsoleLogs((prev) => {
          const last = prev[prev.length - 1];
          if (last && last.ts === line.ts && last.message === line.message) return prev;
          return [...prev, line];
        });
        if (typeof line.progress === 'number') setActiveProgress(line.progress);
        if (line.run_id) setActiveResultRunId(line.run_id);
      },
      onComplete: (runId) => {
        if (!active) return;
        if (runId) setActiveResultRunId(runId);
        void refreshJobs();
        onRefreshLedger();
      },
    });

    return () => {
      active = false;
      unsub();
    };
  }, [activeJobId]);

  useEffect(() => {
    consoleEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [consoleLogs.length]);

  const handleLaunch = async (e: React.FormEvent) => {
    e.preventDefault();
    setLaunching(true);
    setLaunchError(null);
    try {
      let extra: Record<string, unknown> = {};
      const trimmed = extraJson.trim();
      if (trimmed) {
        const parsed: unknown = JSON.parse(trimmed);
        if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
          throw new Error('Extra parameters must be a JSON object');
        }
        extra = parsed as Record<string, unknown>;
      }

      const params: Record<string, unknown> = {
        campaign: campaign.trim() || 'default',
        title: title.trim() || `${jobKind} (${targetAlias || 'offline'})`,
        ...extra,
      };
      if (targetAlias) params.target = targetAlias;
      if (adapterName.trim()) params.adapter_name = adapterName.trim();

      if (jobKind === 'inspect_lora') {
        if (adapterPath.trim()) params.adapter_path = adapterPath.trim();
        if (loraScale.trim() !== '') {
          const sc = Number(loraScale);
          if (!Number.isFinite(sc)) throw new Error('Runtime Scale Multiplier must be a finite number');
          params.lora_scale = sc;
        }
      }

      if (jobKind === 'kl_eval') {
        if (loraSlot.trim() !== '') {
          const slot = Number(loraSlot);
          if (!Number.isInteger(slot) || slot < 0) throw new Error('LoRA Slot must be a non-negative integer');
          params.lora_slot = slot;
        }
        if (loraScale.trim() !== '') {
          const sc = Number(loraScale);
          if (!Number.isFinite(sc)) throw new Error('LoRA Scale must be a finite number');
          params.lora_scale = sc;
        }
      }

      if (jobKind === 'scale_sweep') {
        if (loraSlot.trim() !== '') {
          const slot = Number(loraSlot);
          if (!Number.isInteger(slot) || slot < 0) throw new Error('LoRA Slot must be a non-negative integer');
          params.lora_slot = slot;
        }
        const parsedScales = scalesCsv
          .split(',')
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isFinite(n));
        if (parsedScales.length > 0) params.scales = parsedScales;
      }

      if (jobKind === 'knockout') {
        if (knockoutPrompt.trim()) params.prompt = knockoutPrompt.trim();
        if (knockoutTargetName.trim()) params.target_name = knockoutTargetName.trim();
        const l = Number(layerIndex);
        if (Number.isFinite(l)) params.layer = l;
        const nRand = Number(knockoutNRandom);
        if (Number.isFinite(nRand) && nRand > 0) params.n_random = Math.round(nRand);
        if (knockoutDirectionCsv.trim() !== '') {
          const vec = knockoutDirectionCsv.split(',').map((s) => Number(s.trim()));
          if (vec.some((v) => !Number.isFinite(v))) {
            throw new Error('Direction Vector must be comma-separated finite floats');
          }
          params.direction = vec;
        }
      }

      if (jobKind === 'ccf_surgery') {
        if (adapterPath.trim()) params.adapter_path = adapterPath.trim();
        if (outputPath.trim()) params.output_path = outputPath.trim();
        const lam = Number(lambdaReg);
        if (Number.isFinite(lam)) params.lambda_reg = lam;
      }

      if (jobKind === 'surgery_compress_lora') {
        if (adapterPath.trim()) params.adapter_path = adapterPath.trim();
        if (outputPath.trim()) params.out_dir = outputPath.trim();
        const r = Number(surgeryRank);
        if (Number.isInteger(r) && r >= 1) params.rank = r;
        const mf = Number(surgeryMaxFrob);
        if (Number.isFinite(mf) && mf > 0) params.max_frob = mf;
        params.pad_to_max_rank = surgeryPadToMaxRank;
        if (surgeryRankMapCsv.trim()) {
          const rmap: Record<string, number> = {};
          for (const piece of surgeryRankMapCsv.split(',')) {
            const p = piece.trim();
            if (!p) continue;
            const eq = p.indexOf('=');
            if (eq <= 0) throw new Error(`Invalid rank_map entry '${p}'; expected proj=rank`);
            const k = p.slice(0, eq).trim();
            const v = Number(p.slice(eq + 1).trim());
            if (!Number.isInteger(v) || v < 1) throw new Error(`Invalid rank for '${k}'`);
            rmap[k] = v;
          }
          if (Object.keys(rmap).length > 0) params.rank_map = rmap;
        }
      }

      if (jobKind === 'surgery_merge_loras') {
        const paths = mergeAdapterPathsCsv
          .split(/\r?\n|,/)
          .map((s) => s.trim())
          .filter(Boolean);
        if (paths.length > 0) params.adapter_paths = paths;
        if (outputPath.trim()) params.out_dir = outputPath.trim();
        const weights = mergeWeightsCsv
          .split(',')
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isFinite(n));
        if (weights.length > 0) params.weights = weights;
        const tr = Number(mergeTargetRank);
        if (Number.isInteger(tr) && tr >= 1) params.target_rank = tr;
        const eta = Number(mergeOploraEta);
        if (Number.isFinite(eta)) params.oplora_eta = eta;
        const mf = Number(surgeryMaxFrob);
        if (Number.isFinite(mf) && mf > 0) params.max_frob = mf;
      }

      if (jobKind === 'ingest') {
        if (receiptPath.trim()) params.receipt_path = receiptPath.trim();
      }

      const created = await launchJob({ kind: jobKind, params });
      setJobs((prev) => [created, ...prev.filter((j) => j.job_id !== created.job_id)]);
      setActiveJobId(created.job_id);
    } catch (err: unknown) {
      setLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  useEffect(() => {
    if (!exportSelectionTouched && selectedExportIds.length === 0 && runs.length > 0) {
      setSelectedExportIds(runs.slice(0, 3).map((r) => r.run_id));
    }
  }, [runs, exportSelectionTouched, selectedExportIds.length]);

  const toggleExportRun = (runId: string) => {
    setExportSelectionTouched(true);
    setSelectedExportIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId],
    );
  };

  const handleExport = async () => {
    if (selectedExportIds.length === 0) return;
    setExporting(true);
    setExportError(null);
    try {
      const res = await exportReport({
        run_ids: selectedExportIds,
        title: reportTitle.trim() || 'FlareLab Experiment Report',
        format: reportFormat,
        public_sanitize: publicSanitize,
      });
      setExportResult(res);
    } catch (err: unknown) {
      setExportError(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const handleDownload = () => {
    if (!exportResult) return;
    const ext = exportResult.format === 'html' ? 'html' : 'md';
    const mime = exportResult.format === 'html' ? 'text/html;charset=utf-8' : 'text/markdown;charset=utf-8';
    const blob = new Blob([exportResult.content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(reportTitle || 'flarelab-report').toLowerCase().replace(/[^a-z0-9-]+/g, '-')}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopy = async () => {
    if (!exportResult) return;
    await navigator.clipboard.writeText(exportResult.content);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <>
      <div className="grid-2">
        {/* Experiment Job Launcher */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Experiment Job Launcher</h3>
              <div className="card-subtitle">
                Dispatch bounded instrumentation jobs via <code className="mono">POST api/v1/jobs</code>
              </div>
            </div>
          </div>

          <form onSubmit={(e) => void handleLaunch(e)} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <label className="field-label">
              <span>Experiment Runner Kind</span>
              <select className="select" value={jobKind} onChange={(e) => setJobKind(e.target.value as JobKind)}>
                {JOB_KINDS.map((k) => (
                  <option key={k.value} value={k.value}>
                    {k.label}
                  </option>
                ))}
              </select>
            </label>

            <div className="grid-2">
              <label className="field-label">
                <span>Target Alias</span>
                <select className="select" value={targetAlias} onChange={(e) => setTargetAlias(e.target.value)}>
                  <option value="">offline / none</option>
                  {targets.map((t) => (
                    <option key={t.alias} value={t.alias}>
                      {t.alias} ({t.hardware_class})
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-label">
                <span>Campaign</span>
                <input
                  type="text"
                  className="input"
                  value={campaign}
                  onChange={(e) => setCampaign(e.target.value)}
                  placeholder="e.g. examreflex-tinyerc3"
                />
              </label>
            </div>

            <div className="grid-2">
              <label className="field-label">
                <span>Run Title</span>
                <input
                  type="text"
                  className="input"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Optional descriptive title"
                />
              </label>

              <label className="field-label">
                <span>Adapter Name (optional)</span>
                <input
                  type="text"
                  className="input"
                  value={adapterName}
                  onChange={(e) => setAdapterName(e.target.value)}
                  placeholder="e.g. tinyerc3-r32"
                />
              </label>
            </div>

            {(jobKind === 'inspect_lora' || jobKind === 'ccf_surgery' || jobKind === 'surgery_compress_lora') && (
              <label className="field-label">
                <span>Adapter Path (server-local safetensors file or dir)</span>
                <input
                  type="text"
                  className="input mono"
                  value={adapterPath}
                  onChange={(e) => setAdapterPath(e.target.value)}
                  placeholder="adapter_model.safetensors"
                />
              </label>
            )}

            {jobKind === 'surgery_compress_lora' && (
              <>
                <div className="grid-3">
                  <label className="field-label">
                    <span>Output Directory (confined)</span>
                    <input
                      type="text"
                      className="input mono"
                      value={outputPath}
                      onChange={(e) => setOutputPath(e.target.value)}
                      placeholder="surgery_outputs/adapter-r16"
                    />
                  </label>
                  <label className="field-label">
                    <span>Uniform Rank</span>
                    <input
                      type="number"
                      min="1"
                      step="1"
                      className="input mono"
                      value={surgeryRank}
                      onChange={(e) => setSurgeryRank(e.target.value)}
                    />
                  </label>
                  <label className="field-label">
                    <span>Max ||BA||_F Cap</span>
                    <input
                      type="number"
                      step="0.01"
                      className="input mono"
                      value={surgeryMaxFrob}
                      onChange={(e) => setSurgeryMaxFrob(e.target.value)}
                    />
                  </label>
                </div>
                <div className="grid-2">
                  <label className="field-label">
                    <span>Optional PARA Rank Map (e.g. wo_b=4,w2=8,wkv=12,wq_a=12,wq_b=16)</span>
                    <input
                      type="text"
                      className="input mono"
                      value={surgeryRankMapCsv}
                      onChange={(e) => setSurgeryRankMapCsv(e.target.value)}
                      placeholder="wo_b=4,w2=8,wkv=12,wq_a=12,wq_b=16"
                    />
                  </label>
                  <label className="field-label" style={{ justifyContent: 'flex-end' }}>
                    <span style={{ display: 'flex', alignItems: 'center', gap: 8, paddingTop: 18 }}>
                      <input
                        type="checkbox"
                        checked={surgeryPadToMaxRank}
                        onChange={(e) => setSurgeryPadToMaxRank(e.target.checked)}
                      />
                      Zero-pad PARA ranks to max rank (omit rank_pattern)
                    </span>
                  </label>
                </div>
              </>
            )}

            {jobKind === 'surgery_merge_loras' && (
              <>
                <label className="field-label">
                  <span>Adapter Paths (2+ comma- or newline-separated confined paths, primary first)</span>
                  <textarea
                    rows={2}
                    className="textarea mono"
                    value={mergeAdapterPathsCsv}
                    onChange={(e) => setMergeAdapterPathsCsv(e.target.value)}
                    placeholder="adapters/primary, adapters/secondary"
                  />
                </label>
                <div className="grid-2">
                  <label className="field-label">
                    <span>Output Directory (confined)</span>
                    <input
                      type="text"
                      className="input mono"
                      value={outputPath}
                      onChange={(e) => setOutputPath(e.target.value)}
                      placeholder="surgery_outputs/merged"
                    />
                  </label>
                  <label className="field-label">
                    <span>Weights CSV</span>
                    <input
                      type="text"
                      className="input mono"
                      value={mergeWeightsCsv}
                      onChange={(e) => setMergeWeightsCsv(e.target.value)}
                    />
                  </label>
                </div>
                <div className="grid-3">
                  <label className="field-label">
                    <span>Target Rank</span>
                    <input
                      type="number"
                      min="1"
                      step="1"
                      className="input mono"
                      value={mergeTargetRank}
                      onChange={(e) => setMergeTargetRank(e.target.value)}
                    />
                  </label>
                  <label className="field-label">
                    <span>OPLoRA Eta [0..1]</span>
                    <input
                      type="number"
                      min="0"
                      max="1"
                      step="0.05"
                      className="input mono"
                      value={mergeOploraEta}
                      onChange={(e) => setMergeOploraEta(e.target.value)}
                    />
                  </label>
                  <label className="field-label">
                    <span>Max ||BA||_F Cap</span>
                    <input
                      type="number"
                      step="0.01"
                      className="input mono"
                      value={surgeryMaxFrob}
                      onChange={(e) => setSurgeryMaxFrob(e.target.value)}
                    />
                  </label>
                </div>
              </>
            )}

            {jobKind === 'ccf_surgery' && (
              <div className="grid-2">
                <label className="field-label">
                  <span>Output Path (filtered adapter destination)</span>
                  <input
                    type="text"
                    className="input mono"
                    value={outputPath}
                    onChange={(e) => setOutputPath(e.target.value)}
                    placeholder="filtered_adapter.safetensors"
                  />
                </label>
                <label className="field-label">
                  <span>Lambda Reg (CCF λ, default 0.5)</span>
                  <input
                    type="number"
                    step="0.05"
                    className="input mono"
                    value={lambdaReg}
                    onChange={(e) => setLambdaReg(e.target.value)}
                  />
                </label>
              </div>
            )}

            {jobKind === 'ingest' && (
              <label className="field-label">
                <span>Receipt Path (server-local JSON receipt file)</span>
                <input
                  type="text"
                  className="input mono"
                  value={receiptPath}
                  onChange={(e) => setReceiptPath(e.target.value)}
                  placeholder="receipt.json"
                />
              </label>
            )}

            {jobKind === 'inspect_lora' && (
              <label className="field-label">
                <span>Runtime Scale Multiplier (× adapter alpha/r, default 1.0)</span>
                <input
                  type="number"
                  step="0.05"
                  className="input mono"
                  value={loraScale}
                  onChange={(e) => setLoraScale(e.target.value)}
                  placeholder="1.0"
                />
              </label>
            )}

            {jobKind === 'kl_eval' && (
              <div className="grid-2">
                <label className="field-label">
                  <span>LoRA Slot</span>
                  <input
                    type="number"
                    min="0"
                    step="1"
                    className="input mono"
                    value={loraSlot}
                    onChange={(e) => setLoraSlot(e.target.value)}
                  />
                </label>
                <label className="field-label">
                  <span>LoRA Scale</span>
                  <input
                    type="number"
                    step="0.05"
                    className="input mono"
                    value={loraScale}
                    onChange={(e) => setLoraScale(e.target.value)}
                    placeholder="1.0"
                  />
                </label>
              </div>
            )}

            {jobKind === 'scale_sweep' && (
              <div className="grid-2">
                <label className="field-label">
                  <span>LoRA Slot</span>
                  <input
                    type="number"
                    min="0"
                    step="1"
                    className="input mono"
                    value={loraSlot}
                    onChange={(e) => setLoraSlot(e.target.value)}
                  />
                </label>
                <label className="field-label">
                  <span>Scales CSV</span>
                  <input
                    type="text"
                    className="input mono"
                    value={scalesCsv}
                    onChange={(e) => setScalesCsv(e.target.value)}
                  />
                </label>
              </div>
            )}

            {jobKind === 'knockout' && (
              <>
                <label className="field-label">
                  <span>Prompt</span>
                  <input
                    type="text"
                    className="input"
                    value={knockoutPrompt}
                    onChange={(e) => setKnockoutPrompt(e.target.value)}
                  />
                </label>
                <div className="grid-3">
                  <label className="field-label">
                    <span>Target Name</span>
                    <input
                      type="text"
                      className="input mono"
                      value={knockoutTargetName}
                      onChange={(e) => setKnockoutTargetName(e.target.value)}
                    />
                  </label>
                  <label className="field-label">
                    <span>Layer Index</span>
                    <input
                      type="number"
                      min="0"
                      className="input mono"
                      value={layerIndex}
                      onChange={(e) => setLayerIndex(e.target.value)}
                    />
                  </label>
                  <label className="field-label">
                    <span>Random Controls N</span>
                    <input
                      type="number"
                      min="1"
                      className="input mono"
                      value={knockoutNRandom}
                      onChange={(e) => setKnockoutNRandom(e.target.value)}
                    />
                  </label>
                </div>
                <label className="field-label">
                  <span>Direction Vector (comma-separated floats; leave blank for unit e_0 smoke vector)</span>
                  <input
                    type="text"
                    className="input mono"
                    value={knockoutDirectionCsv}
                    onChange={(e) => setKnockoutDirectionCsv(e.target.value)}
                    placeholder="leave blank for default unit e_0 basis vector"
                  />
                </label>
              </>
            )}

            <label className="field-label">
              <span>Additional Runner Params (JSON object)</span>
              <textarea
                rows={3}
                className="textarea"
                value={extraJson}
                onChange={(e) => setExtraJson(e.target.value)}
              />
            </label>

            {launchError && <div className="banner-error">{launchError}</div>}

            <div className="toolbar-row">
              <button type="submit" className="btn btn-primary" disabled={launching}>
                <Play size={13} />
                {launching ? 'Submitting…' : `Launch ${jobKind}`}
              </button>
            </div>
          </form>
        </div>

        {/* Live Job History & Streaming Console */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h3 className="card-title">
                <Terminal size={15} color="var(--accent-cyan)" />
                Job History &amp; Live Log Stream
              </h3>
              <div className="card-subtitle">
                WebSocket stream (<code className="mono">WS api/v1/jobs/&#123;id&#125;/stream</code>) with automatic HTTP polling fallback
              </div>
            </div>
            <div className="toolbar-row">
              <span className="badge badge-info mono">stream: {streamStatus}</span>
              <button type="button" className="btn btn-sm" onClick={() => void refreshJobs()}>
                <RefreshCw size={12} />
                Refresh
              </button>
            </div>
          </div>

          <div className="table-wrap" style={{ maxHeight: 165, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Kind</th>
                  <th>Status</th>
                  <th className="num">Progress</th>
                  <th>Run</th>
                </tr>
              </thead>
              <tbody>
                {jobs.length === 0 ? (
                  <tr>
                    <td colSpan={5} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 18 }}>
                      No jobs submitted yet.
                    </td>
                  </tr>
                ) : (
                  jobs.map((j) => (
                    <tr
                      key={j.job_id}
                      className={`clickable ${j.job_id === activeJobId ? 'selected-row' : ''}`}
                      onClick={() => setActiveJobId(j.job_id)}
                    >
                      <td className="mono">{j.job_id}</td>
                      <td className="mono">{j.kind}</td>
                      <td>
                        <JobStatusBadge status={j.status} />
                      </td>
                      <td className="num">{Math.round((j.progress ?? 0) * 100)}%</td>
                      <td>
                        {j.run_id ? (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              onInspectRun(j.run_id!);
                            }}
                          >
                            <ExternalLink size={11} />
                            {shortId(j.run_id, 16)}
                          </button>
                        ) : (
                          '—'
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          <div>
            <div className="toolbar-row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
              <span className="kpi-label">
                Console: {activeJobId ?? 'select a job'} ({Math.round(activeProgress * 100)}%)
              </span>
              {activeResultRunId && (
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => onInspectRun(activeResultRunId)}
                >
                  <ExternalLink size={12} />
                  Inspect Output Run
                </button>
              )}
            </div>
            <div className="progress-track" style={{ marginBottom: 8 }}>
              <div className="progress-fill" style={{ width: `${Math.min(100, Math.round(activeProgress * 100))}%` }} />
            </div>
            <div className="log-console">
              {consoleLogs.length === 0 ? (
                <span style={{ color: 'var(--text-muted)' }}>Waiting for job log lines…</span>
              ) : (
                consoleLogs.map((ln, idx) => (
                  <div key={`${ln.ts}-${idx}`} className="log-line">
                    <span className="log-ts">{fmtTimestamp(ln.ts)}</span>
                    <span className={`log-lvl-${(ln.level || 'info').toLowerCase()}`}>
                      [{(ln.level || 'INFO').toUpperCase()}]
                    </span>
                    <span>{ln.message}</span>
                  </div>
                ))
              )}
              <div ref={consoleEndRef} />
            </div>
          </div>
        </div>
      </div>

      {/* One-Click Report Exporter */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <FileText size={15} color="var(--accent-cyan)" />
              One-Click Report Exporter &amp; Public Hygiene Leak Scanner
            </h3>
            <div className="card-subtitle">
              Select 1..N runs to compile a public-ready Markdown or HTML report with Mandatory First-Viewport Headline Quartet.
            </div>
          </div>
          <div className="toolbar-row">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setExportSelectionTouched(true);
                setSelectedExportIds(runs.filter((r) => r.gates.overall_pass).map((r) => r.run_id));
              }}
            >
              Select Passing ({runs.filter((r) => r.gates.overall_pass).length})
            </button>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => {
                setExportSelectionTouched(true);
                setSelectedExportIds([]);
              }}
            >
              Clear
            </button>
          </div>
        </div>

        <div className="grid-2">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="table-wrap" style={{ maxHeight: 230, overflowY: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 7 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: 32 }}>Sel</th>
                    <th>Run Title</th>
                    <th>Campaign</th>
                    <th>Suite</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr key={r.run_id} className="clickable" onClick={() => toggleExportRun(r.run_id)}>
                      <td>
                        <input
                          type="checkbox"
                          checked={selectedExportIds.includes(r.run_id)}
                          onChange={() => toggleExportRun(r.run_id)}
                          onClick={(e) => e.stopPropagation()}
                        />
                      </td>
                      <td style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{r.title}</td>
                      <td className="mono">{r.campaign}</td>
                      <td className="mono">{r.suite}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid-2">
              <label className="field-label">
                <span>Report Title</span>
                <input
                  type="text"
                  className="input"
                  value={reportTitle}
                  onChange={(e) => setReportTitle(e.target.value)}
                />
              </label>
              <label className="field-label">
                <span>Output Format</span>
                <select
                  className="select"
                  value={reportFormat}
                  onChange={(e) => setReportFormat(e.target.value as 'markdown' | 'html')}
                >
                  <option value="markdown">Markdown (.md)</option>
                  <option value="html">Standalone HTML (.html)</option>
                </select>
              </label>
            </div>

            <div className="toolbar-row" style={{ justifyContent: 'space-between' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12.5, cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={publicSanitize}
                  onChange={(e) => setPublicSanitize(e.target.checked)}
                />
                Enforce public-audience sanitization &amp; leak scanning
              </label>

              <button
                type="button"
                className="btn btn-primary"
                disabled={selectedExportIds.length === 0 || exporting}
                onClick={() => void handleExport()}
              >
                <FileText size={13} />
                {exporting ? 'Exporting…' : `Export Report (${selectedExportIds.length} runs)`}
              </button>
            </div>

            {exportError && <div className="banner-error">{exportError}</div>}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {exportResult ? (
              <>
                <div className="toolbar-row" style={{ justifyContent: 'space-between' }}>
                  {exportResult.leak_check.clean ? (
                    <span className="badge badge-pass">
                      <CheckCircle2 size={12} />
                      Leak Scanner: 0 leaks (CLEAN)
                    </span>
                  ) : (
                    <span className="badge badge-fail">
                      <AlertTriangle size={12} />
                      Leak Scanner: {exportResult.leak_check.findings.length} finding(s)
                    </span>
                  )}
                  <div className="toolbar-row">
                    <button type="button" className="btn btn-sm" onClick={() => void handleCopy()}>
                      <Copy size={12} />
                      {copied ? 'Copied!' : 'Copy'}
                    </button>
                    <button type="button" className="btn btn-sm btn-primary" onClick={handleDownload}>
                      <Download size={12} />
                      Download .{exportResult.format === 'html' ? 'html' : 'md'}
                    </button>
                  </div>
                </div>

                {!exportResult.leak_check.clean && (
                  <div className="banner-error">
                    <strong>Leak findings:</strong> {exportResult.leak_check.findings.join('; ')}
                  </div>
                )}

                <div className="grid-2">
                  <div className="quartet-card">
                    <span className="kpi-label">Prefill</span>
                    <span style={{ fontSize: 12 }}>{exportResult.headline_quartet.prefill_summary}</span>
                  </div>
                  <div className="quartet-card">
                    <span className="kpi-label">Decode</span>
                    <span style={{ fontSize: 12 }}>{exportResult.headline_quartet.decode_summary}</span>
                  </div>
                  <div className="quartet-card">
                    <span className="kpi-label">Live KV Tiers</span>
                    <span style={{ fontSize: 12 }}>{exportResult.headline_quartet.kv_tiers_summary}</span>
                  </div>
                  <div className="quartet-card">
                    <span className="kpi-label">Quality &amp; Reasoning</span>
                    <span style={{ fontSize: 12 }}>{exportResult.headline_quartet.quality_reasoning_summary}</span>
                  </div>
                </div>

                {exportResult.format === 'html' ? (
                  <iframe
                    title="Exported HTML Report Preview"
                    className="iframe-preview"
                    sandbox=""
                    srcDoc={exportResult.content}
                  />
                ) : (
                  <pre className="log-console" style={{ maxHeight: 380, margin: 0 }}>
                    {exportResult.content}
                  </pre>
                )}
              </>
            ) : (
              <div className="empty-card" style={{ height: '100%', justifyContent: 'center' }}>
                <div className="empty-title">Report Preview Ready</div>
                <div className="empty-desc">
                  Choose runs on the left and click Export Report to inspect the Headline Quartet, verify 0 leaks, and download Markdown or standalone HTML.
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
