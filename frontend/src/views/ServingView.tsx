import { useMemo, useState } from 'react';
import type { EChartsOption, ECElementEvent } from 'echarts';
import type {
  JobKind,
  OverviewResponse,
  RunDetail,
  RunSummary,
  ThemeMode,
} from '../types/api';
import { EChartBox } from '../components/EChartBox';
import { RunPickerBar } from '../components/RunPickerBar';
import { EmptyArtifactState } from '../components/EmptyArtifactState';
import { GateStatusBadge } from '../components/GateBadge';
import { axisStyle, baseChartOption, PALETTE } from '../theme/echartsTheme';
import { escapeHtml, fmtBytes, fmtCompact, fmtMs, fmtNum, fmtPct } from '../utils/format';

export interface ServingViewProps {
  overview: OverviewResponse | null;
  runs: RunSummary[];
  selectedRunId: string | null;
  runDetail: RunDetail | null;
  loading: boolean;
  theme: ThemeMode;
  onSelectRun: (runId: string) => void;
  onLaunchJobKind: (kind: JobKind) => void;
}

export function ServingView({
  overview,
  runs,
  selectedRunId,
  runDetail,
  loading,
  theme,
  onSelectRun,
  onLaunchJobKind,
}: ServingViewProps) {
  const [paretoSource, setParetoSource] = useState<'run' | 'overview'>('run');
  const [concurrencyDomain, setConcurrencyDomain] = useState<'all' | 'code' | 'prose'>('all');

  const quartet = runDetail?.artifacts.headline_quartet;
  const sweep = runDetail?.artifacts.pareto_sweep;
  const dspark = runDetail?.artifacts.dspark_depth;
  const conc = runDetail?.artifacts.concurrency_matrix;
  const release = runDetail?.artifacts.release_offload;
  const secChecks = runDetail?.artifacts.security_checks;

  const effectiveParetoMode = sweep?.points?.length ? paretoSource : 'overview';

  const paretoOption = useMemo<EChartsOption | null>(() => {
    if (effectiveParetoMode === 'run' && sweep?.points?.length) {
      const pts = sweep.points.map((p) => ({
        value: [p.anchor_kl_fwd, p.target_score, p.dspark_tau ?? 1.5, p.decode_tps ?? 0],
        paramValue: p.param_value,
        deltaNll: p.target_delta_nll,
      }));
      return {
        ...baseChartOption(theme),
        tooltip: {
          ...baseChartOption(theme).tooltip,
          trigger: 'item',
          formatter: (params: unknown) => {
            const p = params as {
              data: { value: [number, number, number, number]; paramValue: number; deltaNll: number };
            };
            const d = p.data;
            return `${escapeHtml(sweep.sweep_param)} = <b>${d.paramValue}</b><br/>Anchor KL: ${d.value[0].toFixed(5)} nats<br/>Target Score: ${d.value[1].toFixed(4)} (ΔNLL ${d.deltaNll.toFixed(4)})<br/>DSpark τ: ${d.value[2].toFixed(2)} • Decode: ${d.value[3].toFixed(1)} tok/s`;
          },
        },
        xAxis: { type: 'value', ...axisStyle(theme, 'Anchor Forward KL (nats)') },
        yAxis: { type: 'value', ...axisStyle(theme, 'Target Score') },
        series: [
          {
            name: `${sweep.sweep_param} Pareto`,
            type: 'scatter',
            data: pts,
            symbolSize: (val: number[]) => Math.max(11, Math.min(30, (val[2] || 1.5) * 8)),
            itemStyle: { color: PALETTE.cyan, opacity: 0.88, borderColor: '#0f172a', borderWidth: 1 },
          },
          {
            name: 'Sweep Trajectory',
            type: 'line',
            showSymbol: false,
            data: sweep.points.map((p) => [p.anchor_kl_fwd, p.target_score]),
            lineStyle: { color: PALETTE.cyan, type: 'dashed', width: 1.4, opacity: 0.65 },
          },
        ],
      };
    }

    const crossPts = (overview?.pareto_points ?? []).filter(
      (p) => typeof p.anchor_kl_fwd === 'number' && typeof p.target_gain === 'number',
    );
    if (!crossPts.length) return null;

    const passPts = crossPts.filter((p) => p.overall_pass);
    const failPts = crossPts.filter((p) => !p.overall_pass);
    const toDatum = (p: (typeof crossPts)[number]) => ({
      value: [p.anchor_kl_fwd as number, p.target_gain as number, p.dspark_tau ?? 1.5, p.decode_c1_code ?? 0],
      name: p.label,
      runId: p.run_id,
      campaign: p.campaign,
      scale: p.lora_scale,
    });

    return {
      ...baseChartOption(theme),
      tooltip: {
        ...baseChartOption(theme).tooltip,
        trigger: 'item',
        formatter: (params: unknown) => {
          const p = params as {
            data: { value: [number, number, number, number]; name: string; campaign: string; scale: number | null };
          };
          const d = p.data;
          return `<b>${escapeHtml(d.name)}</b> (${escapeHtml(d.campaign)})<br/>Anchor KL: ${d.value[0].toFixed(5)} nats<br/>Target Gain: ${d.value[1].toFixed(4)}<br/>DSpark τ: ${d.value[2].toFixed(2)} • C=1 Code: ${d.value[3].toFixed(1)} tok/s`;
        },
      },
      xAxis: { type: 'value', ...axisStyle(theme, 'Anchor Forward KL (nats)') },
      yAxis: { type: 'value', ...axisStyle(theme, 'Target Gain / ΔNLL') },
      series: [
        {
          name: 'Gate PASS',
          type: 'scatter',
          data: passPts.map(toDatum),
          symbolSize: (val: number[]) => Math.max(11, Math.min(28, (val[2] || 1.5) * 8)),
          itemStyle: { color: PALETTE.emerald, opacity: 0.9 },
        },
        {
          name: 'Gate FAIL',
          type: 'scatter',
          data: failPts.map(toDatum),
          symbolSize: (val: number[]) => Math.max(11, Math.min(28, (val[2] || 1.5) * 8)),
          itemStyle: { color: PALETTE.rose, opacity: 0.9 },
        },
      ],
    };
  }, [effectiveParetoMode, sweep, overview, theme]);

  const handleParetoClick = (ev: ECElementEvent) => {
    const datum = ev.data as { runId?: string } | undefined;
    if (datum?.runId) {
      onSelectRun(datum.runId);
    }
  };

  const dsparkOption = useMemo<EChartsOption | null>(() => {
    if (!dspark?.depths?.length) return null;
    const xLabels = dspark.depths.map((k) => `k=${k}`);
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: xLabels, ...axisStyle(theme, 'Draft Token Depth') },
      yAxis: { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Acceptance Probability p_accept(k)') },
      series: [
        {
          name: 'Base Code',
          type: 'line',
          data: dspark.base_code,
          itemStyle: { color: PALETTE.violet },
          lineStyle: { type: 'dashed', width: 2 },
        },
        {
          name: 'Candidate Code',
          type: 'line',
          data: dspark.cand_code,
          itemStyle: { color: PALETTE.cyan },
          lineStyle: { width: 2.4 },
        },
        {
          name: 'Base Prose',
          type: 'line',
          data: dspark.base_prose,
          itemStyle: { color: PALETTE.slate },
          lineStyle: { type: 'dashed', width: 2 },
        },
        {
          name: 'Candidate Prose',
          type: 'line',
          data: dspark.cand_prose,
          itemStyle: { color: PALETTE.emerald },
          lineStyle: { width: 2.4 },
        },
      ],
    };
  }, [dspark, theme]);

  const filteredConcRows = useMemo(() => {
    if (!conc?.rows?.length) return [];
    if (concurrencyDomain === 'all') return conc.rows;
    return conc.rows.filter((r) => r.domain.toLowerCase() === concurrencyDomain);
  }, [conc, concurrencyDomain]);

  const concurrencyChartOption = useMemo<EChartsOption | null>(() => {
    if (!filteredConcRows.length) return null;
    const labels = filteredConcRows.map(
      (r) => `${r.variant} • ${r.domain} C=${r.concurrency}${r.is_synthetic ? ' [syn]' : ''}`,
    );
    return {
      ...baseChartOption(theme),
      grid: { left: 56, right: 20, top: 38, bottom: 72 },
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: {
        type: 'category',
        data: labels,
        ...axisStyle(theme),
        axisLabel: { ...axisStyle(theme).axisLabel, rotate: 24 },
      },
      yAxis: { type: 'value', ...axisStyle(theme, 'Decode Throughput (tok/s)') },
      series: [
        {
          name: 'Aggregate tok/s',
          type: 'bar',
          data: filteredConcRows.map((r) => r.decode_agg_tps),
          itemStyle: { color: PALETTE.cyan, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'Per-Request Median tok/s',
          type: 'bar',
          data: filteredConcRows.map((r) => r.decode_med_req_tps),
          itemStyle: { color: PALETTE.emerald, borderRadius: [3, 3, 0, 0] },
        },
      ],
    };
  }, [filteredConcRows, theme]);

  return (
    <>
      <RunPickerBar
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={onSelectRun}
        runDetail={runDetail}
        loading={loading}
      />

      {quartet && (
        <div className="quartet-grid">
          <div className="quartet-card">
            <span className="kpi-label">1. Prefill (Cold &amp; Warm NVMe)</span>
            <span style={{ fontSize: 12.5 }}>{quartet.prefill_summary}</span>
          </div>
          <div className="quartet-card">
            <span className="kpi-label">2. Decode (C=1 &amp; C&gt;1, Code &amp; Prose)</span>
            <span style={{ fontSize: 12.5 }}>{quartet.decode_summary}</span>
          </div>
          <div className="quartet-card">
            <span className="kpi-label">3. Live KV Cache Tiers</span>
            <span style={{ fontSize: 12.5 }}>{quartet.kv_tiers_summary}</span>
          </div>
          <div className="quartet-card">
            <span className="kpi-label">4. Quality &amp; Reasoning Level</span>
            <span style={{ fontSize: 12.5 }}>{quartet.quality_reasoning_summary}</span>
          </div>
        </div>
      )}

      <div className="grid-2">
        {paretoOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">3-Axis Operating Pareto</h3>
                <div className="card-subtitle">
                  Anchor KL vs Target Gain / Score (bubble size scaled by DSpark τ)
                </div>
              </div>
              {sweep?.points?.length ? (
                <div className="segmented">
                  <button
                    type="button"
                    className={effectiveParetoMode === 'run' ? 'active' : ''}
                    onClick={() => setParetoSource('run')}
                  >
                    Run Sweep
                  </button>
                  <button
                    type="button"
                    className={effectiveParetoMode === 'overview' ? 'active' : ''}
                    onClick={() => setParetoSource('overview')}
                  >
                    Cross-Run Ledger
                  </button>
                </div>
              ) : (
                <span className="tag-chip">Cross-Run Ledger (click point to inspect)</span>
              )}
            </div>
            <EChartBox option={paretoOption} height={300} onClick={handleParetoClick} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="pareto_sweep"
            title="No Pareto Sweep Points Available"
            description="Select a run containing pareto_sweep or launch scale_sweep to trace the KL vs Target Gain vs DSpark τ frontier."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="scale_sweep"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}

        {dspark && dsparkOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Speculative Depth Survival Curve p_accept(k)</h3>
                <div className="card-subtitle">Base vs Candidate acceptance probability across Code &amp; Prose</div>
              </div>
              {dspark.verify_kl_p50 !== null && (
                <span className="badge badge-info mono">
                  Lossless Verify KL p50: {fmtNum(dspark.verify_kl_p50, 5)}
                </span>
              )}
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Code τ (Base → Cand)</span>
                <span className="metric-pill-val">
                  {fmtNum(dspark.tau_base_code, 2)} → {fmtNum(dspark.tau_cand_code, 2)}
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Prose τ (Base → Cand)</span>
                <span className="metric-pill-val">
                  {fmtNum(dspark.tau_base_prose, 2)} → {fmtNum(dspark.tau_cand_prose, 2)}
                </span>
              </div>
            </div>
            <EChartBox option={dsparkOption} height={240} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="dspark_depth"
            title="No Speculative Depth Survival Artifact in This Run"
            description="Pick a run containing dspark_depth to inspect p_accept(k=1..7) across Code & Prose."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}
      </div>

      {conc?.rows?.length ? (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Realistic 300k + 4k/16k Agentic Concurrency Matrix</h3>
              <div className="card-subtitle">
                Code &amp; Prose split across C=1 / C=4 / C=8 (any synthetic short-context rows explicitly marked secondary)
              </div>
            </div>
            <div className="segmented">
              <button
                type="button"
                className={concurrencyDomain === 'all' ? 'active' : ''}
                onClick={() => setConcurrencyDomain('all')}
              >
                All
              </button>
              <button
                type="button"
                className={concurrencyDomain === 'code' ? 'active' : ''}
                onClick={() => setConcurrencyDomain('code')}
              >
                Code
              </button>
              <button
                type="button"
                className={concurrencyDomain === 'prose' ? 'active' : ''}
                onClick={() => setConcurrencyDomain('prose')}
              >
                Prose
              </button>
            </div>
          </div>

          {concurrencyChartOption && <EChartBox option={concurrencyChartOption} height={270} />}

          <div className="table-wrap" style={{ marginTop: 12 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Variant</th>
                  <th>Domain</th>
                  <th>Workload</th>
                  <th className="num">C</th>
                  <th className="num">Prefill tok/s</th>
                  <th className="num">TTFT p50</th>
                  <th className="num">Agg tok/s</th>
                  <th className="num">Med Req tok/s</th>
                  <th className="num">DSpark τ</th>
                  <th className="num">Cache Hit</th>
                  <th className="num">CJK</th>
                </tr>
              </thead>
              <tbody>
                {filteredConcRows.map((row, idx) => (
                  <tr key={`${row.variant}-${row.domain}-${row.concurrency}-${idx}`} className={row.is_synthetic ? 'synthetic-row' : undefined}>
                    <td style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                      {row.variant}{' '}
                      {row.is_synthetic && (
                        <span className="badge badge-warn" title="Secondary synthetic reference (not realistic 200k–500k agentic concurrency)">
                          Synthetic Ref
                        </span>
                      )}
                    </td>
                    <td>
                      <span className="tag-chip">{row.domain}</span>
                    </td>
                    <td className="mono">
                      {fmtCompact(row.context_tokens, 0)} + {fmtCompact(row.delta_tokens, 0)}
                    </td>
                    <td className="num">{row.concurrency}</td>
                    <td className="num">{row.prefill_tps !== null ? fmtCompact(row.prefill_tps, 2) : '—'}</td>
                    <td className="num">{fmtMs(row.ttft_p50_ms, 1)}</td>
                    <td className="num" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                      {fmtNum(row.decode_agg_tps, 1)}
                    </td>
                    <td className="num">{fmtNum(row.decode_med_req_tps, 1)}</td>
                    <td className="num">{row.dspark_tau !== null ? fmtNum(row.dspark_tau, 2) : '—'}</td>
                    <td className="num">{fmtPct(row.cache_hit_ratio, 1)}</td>
                    <td className="num">{row.cjk_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <EmptyArtifactState
          artifactKey="concurrency_matrix"
          title="No Concurrency Matrix Artifact in This Run"
          description="Pick a run containing concurrency_matrix to view realistic 300k Code & Prose C=1/C=4/C=8 throughput and TTFT."
          runs={runs}
          onSelectRun={onSelectRun}
          suggestedJobKind="serving_bench"
          onLaunchJobKind={onLaunchJobKind}
        />
      )}

      <div className="grid-2">
        {release ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Release Qualification: Offload &amp; Non-Blocking 300k</h3>
                <div className="card-subtitle">Cold-restart NVMe reload, zero-tax ratio, VmSwap, and Xid telemetry</div>
              </div>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Zero-Tax Ratio</span>
                <span className="metric-pill-val">{fmtNum(release.zero_tax_ratio, 4)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Host VmSwap</span>
                <span className="metric-pill-val">{fmtBytes(release.vm_swap_bytes)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">GPU Xid Delta</span>
                <span className="metric-pill-val">+{release.xid_delta ?? 0}</span>
              </div>
              {release.nonblocking_300k && (
                <>
                  <div className="metric-pill">
                    <span className="metric-pill-label">300k Max Pause</span>
                    <span className="metric-pill-val">{fmtMs(release.nonblocking_300k.short_max_pause_ms, 1)}</span>
                  </div>
                  <div className="metric-pill">
                    <span className="metric-pill-label">Short TTFT p50</span>
                    <span className="metric-pill-val">{fmtMs(release.nonblocking_300k.short_ttft_p50_ms, 1)}</span>
                  </div>
                  <div className="metric-pill">
                    <span className="metric-pill-label">Concurrent Shorts</span>
                    <span className="metric-pill-val">{release.nonblocking_300k.short_requests_completed}</span>
                  </div>
                </>
              )}
            </div>

            {release.cold_restart_nvme?.length > 0 && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Cold-Restart Prefix</th>
                      <th className="num">Context</th>
                      <th className="num">Reload TTFT</th>
                      <th className="num">Cache Hit %</th>
                      <th className="num">CRC Errs</th>
                      <th>Needle</th>
                    </tr>
                  </thead>
                  <tbody>
                    {release.cold_restart_nvme.map((nv, i) => (
                      <tr key={`${nv.label}-${i}`}>
                        <td style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{nv.label}</td>
                        <td className="num">{fmtCompact(nv.context_tokens, 1)}</td>
                        <td className="num">{fmtMs(nv.ttft_ms, 2)}</td>
                        <td className="num">{fmtNum(nv.cache_hit_pct, 4)}%</td>
                        <td className="num">{nv.crc_errors}</td>
                        <td>
                          <GateStatusBadge status={nv.needle_pass ? 'pass' : 'fail'} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="release_offload"
            title="No Release Offload Artifact in This Run"
            description="Pick a run containing release_offload to inspect Cold-Restart NVMe reload, non-blocking 300k pause, VmSwap, and Xids."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}

        {secChecks && secChecks.length > 0 ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Security Hardening Gate Checklist</h3>
                <div className="card-subtitle">Admin auth, KV isolation, ReDoS bounds, and Vision ON verification</div>
              </div>
              <span className="tag-chip mono">
                {secChecks.filter((c) => c.status === 'pass').length} / {secChecks.length} PASS
              </span>
            </div>
            <div className="table-wrap" style={{ maxHeight: 330, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Check</th>
                    <th>Status</th>
                    <th className="num">Latency</th>
                    <th>Detail</th>
                  </tr>
                </thead>
                <tbody>
                  {secChecks.map((chk) => (
                    <tr key={chk.id}>
                      <td className="mono">{chk.id}</td>
                      <td style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{chk.name}</td>
                      <td>
                        <GateStatusBadge status={chk.status} />
                      </td>
                      <td className="num">{fmtMs(chk.latency_ms, 1)}</td>
                      <td style={{ fontSize: 12 }}>{chk.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="security_checks"
            title="No Security Hardening Checks in This Run"
            description="Pick a run with security_checks or launch security_gate from Experiment Launcher."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="security_gate"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}
      </div>
    </>
  );
}
