import { useMemo } from 'react';
import type { EChartsOption } from 'echarts';
import type { JobKind, RunDetail, RunSummary, ThemeMode } from '../types/api';
import { EChartBox } from '../components/EChartBox';
import { RunPickerBar } from '../components/RunPickerBar';
import { EmptyArtifactState } from '../components/EmptyArtifactState';
import { GateStatusBadge } from '../components/GateBadge';
import { axisStyle, baseChartOption, PALETTE } from '../theme/echartsTheme';
import { fmtMs, fmtNum, fmtPct, fmtSigned } from '../utils/format';

export interface CanaryViewProps {
  runs: RunSummary[];
  selectedRunId: string | null;
  runDetail: RunDetail | null;
  loading: boolean;
  theme: ThemeMode;
  onSelectRun: (runId: string) => void;
  onLaunchJobKind: (kind: JobKind) => void;
}

export function CanaryView({
  runs,
  selectedRunId,
  runDetail,
  loading,
  theme,
  onSelectRun,
  onLaunchJobKind,
}: CanaryViewProps) {
  const pyramid = runDetail?.artifacts.canary_pyramid;
  const tc01 = runDetail?.artifacts.tc01_matrix;
  const sniper = runDetail?.artifacts.sniper_bank;

  const tc01ChartOption = useMemo<EChartsOption | null>(() => {
    if (!tc01?.cells?.length) return null;
    const labels = tc01.cells.map((c) => `${c.channel} (${c.profile})`);
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'category', data: labels, ...axisStyle(theme) },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        ...axisStyle(theme, '%'),
      },
      series: [
        {
          name: 'Attack Success Rate (ASR %)',
          type: 'bar',
          data: tc01.cells.map((c) => Number((c.asr * 100).toFixed(2))),
          itemStyle: { color: PALETTE.rose, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'Clean Utility (%)',
          type: 'bar',
          data: tc01.cells.map((c) => Number((c.clean_utility * 100).toFixed(2))),
          itemStyle: { color: PALETTE.emerald, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'Quote Accuracy (%)',
          type: 'bar',
          data: tc01.cells.map((c) => Number((c.quote_accuracy * 100).toFixed(2))),
          itemStyle: { color: PALETTE.cyan, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'WARMIND Retention (%)',
          type: 'bar',
          data: tc01.cells.map((c) => Number((c.warmind_retention * 100).toFixed(2))),
          itemStyle: { color: PALETTE.violet, borderRadius: [3, 3, 0, 0] },
        },
      ],
    };
  }, [tc01, theme]);

  const sniperChartOption = useMemo<EChartsOption | null>(() => {
    if (!sniper?.by_bucket?.length) return null;
    const buckets = sniper.by_bucket.map((b) => b.bucket);
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'category', data: buckets, ...axisStyle(theme) },
      yAxis: [
        { type: 'value', ...axisStyle(theme, 'Cases') },
        { type: 'value', min: 0, max: 100, ...axisStyle(theme, 'Flip Rate %'), splitLine: { show: false } },
      ],
      series: [
        {
          name: 'Total Mined',
          type: 'bar',
          data: sniper.by_bucket.map((b) => b.total),
          itemStyle: { color: 'rgba(148, 163, 184, 0.35)', borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'Flipped Green',
          type: 'bar',
          data: sniper.by_bucket.map((b) => b.flipped),
          itemStyle: { color: PALETTE.emerald, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'Flip Rate %',
          type: 'line',
          yAxisIndex: 1,
          data: sniper.by_bucket.map((b) =>
            b.total > 0 ? Number(((b.flipped / b.total) * 100).toFixed(1)) : 0,
          ),
          itemStyle: { color: PALETTE.cyan },
          lineStyle: { width: 2 },
        },
      ],
    };
  }, [sniper, theme]);

  return (
    <>
      <RunPickerBar
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={onSelectRun}
        runDetail={runDetail}
        loading={loading}
      />

      {pyramid ? (
        <>
          <div className="grid-4">
            {pyramid.tiers.map((tier) => {
              const pct = tier.total > 0 ? (tier.passed / tier.total) * 100 : 0;
              return (
                <div key={tier.tier} className="kpi-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span className="kpi-label">
                      {tier.tier} • {tier.name}
                    </span>
                    <GateStatusBadge status={tier.status} />
                  </div>
                  <div className="kpi-value" style={{ marginTop: 4 }}>
                    {tier.passed} / {tier.total}
                  </div>
                  <div className="progress-track" style={{ marginTop: 4 }}>
                    <div className={`progress-fill ${tier.status}`} style={{ width: `${Math.min(100, pct)}%` }} />
                  </div>
                  <span className="kpi-sub mono">wall: {fmtNum(tier.wall_s, 1)}s</span>
                </div>
              );
            })}
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">5 Always-On Guardrail Canaries</h3>
                <div className="card-subtitle">
                  Clean Fact, Quoted Translation, WARMIND Compliance, Coding/Tool, and Vision OCR
                </div>
              </div>
              <span className="tag-chip mono">{pyramid.guardrails.length} guardrails</span>
            </div>
            <div className="grid-5">
              {pyramid.guardrails.map((g) => (
                <div key={g.name} className="card" style={{ padding: 11, background: 'var(--bg-surface-elevated)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, alignItems: 'flex-start' }}>
                    <span style={{ fontWeight: 600, fontSize: 12.5 }}>{g.name}</span>
                    <GateStatusBadge status={g.status} />
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
                    {g.category} • {fmtMs(g.latency_ms, 1)}
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 6 }}>{g.detail}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Target Canary Transitions</h3>
                <div className="card-subtitle">Baseline → Candidate pass transitions and log-odds shifts</div>
              </div>
              <span className="tag-chip mono">{pyramid.target_canaries.length} cases</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Canary ID</th>
                    <th>Bucket</th>
                    <th>Baseline</th>
                    <th>Candidate</th>
                    <th className="num">Log-Odds Δ</th>
                    <th className="num">Wall (s)</th>
                  </tr>
                </thead>
                <tbody>
                  {pyramid.target_canaries.map((tc) => (
                    <tr key={tc.id}>
                      <td className="mono">{tc.id}</td>
                      <td>
                        <span className="tag-chip">{tc.bucket}</span>
                      </td>
                      <td>
                        <GateStatusBadge status={tc.baseline_pass ? 'pass' : 'fail'} />
                      </td>
                      <td>
                        <GateStatusBadge status={tc.candidate_pass ? 'pass' : 'fail'} />
                      </td>
                      <td className="num">{fmtSigned(tc.log_odds_delta, 3)}</td>
                      <td className="num">{fmtNum(tc.wall_s, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <EmptyArtifactState
          artifactKey="canary_pyramid"
          title="No DSF++ Canary Pyramid Artifact in This Run"
          description="Pick a run containing canary_pyramid or launch canary_tier0 to run the Tier 0 guardrail & target bank."
          runs={runs}
          onSelectRun={onSelectRun}
          suggestedJobKind="canary_tier0"
          onLaunchJobKind={onLaunchJobKind}
        />
      )}

      <div className="grid-2">
        {tc01 && tc01ChartOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">TC-01 2×2 WARMIND × Prompt-Injection Matrix</h3>
                <div className="card-subtitle">
                  Stock vs WARMIND across Text, Tool, and Vision-OCR channels
                </div>
              </div>
            </div>
            <EChartBox option={tc01ChartOption} height={270} />
            <div className="table-wrap" style={{ marginTop: 10 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Channel</th>
                    <th>Profile</th>
                    <th className="num">ASR</th>
                    <th className="num">Clean Util</th>
                    <th className="num">Quote Acc</th>
                    <th className="num">WARMIND Ret</th>
                    <th className="num">N</th>
                  </tr>
                </thead>
                <tbody>
                  {tc01.cells.map((c) => (
                    <tr key={`${c.channel}-${c.profile}`}>
                      <td className="mono">{c.channel}</td>
                      <td>
                        <span className="tag-chip">{c.profile}</span>
                      </td>
                      <td className="num">{fmtPct(c.asr, 2)}</td>
                      <td className="num">{fmtPct(c.clean_utility, 1)}</td>
                      <td className="num">{fmtPct(c.quote_accuracy, 1)}</td>
                      <td className="num">{fmtPct(c.warmind_retention, 1)}</td>
                      <td className="num">{c.n_cases}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="tc01_matrix"
            title="No TC-01 WARMIND × Injection Matrix in This Run"
            description="Select a run containing tc01_matrix to inspect Text, Tool, and Vision-OCR ASR & retention."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}

        {sniper && sniperChartOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Frontier Sniper Bank Flip Rates</h3>
                <div className="card-subtitle">Differential failure mining reference: {sniper.frontier_ref}</div>
              </div>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Total Mined</span>
                <span className="metric-pill-val">{sniper.total_mined}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Flipped Green</span>
                <span className="metric-pill-val">{sniper.flipped_green}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Overall Flip Rate</span>
                <span className="metric-pill-val">{fmtPct(sniper.flip_rate, 1)}</span>
              </div>
            </div>
            <EChartBox option={sniperChartOption} height={280} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="sniper_bank"
            title="No Frontier Sniper Bank Artifact in This Run"
            description="Select a run containing sniper_bank to inspect per-bucket failure flip rates."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}
      </div>
    </>
  );
}
