import { useMemo, useState } from 'react';
import type { EChartsOption } from 'echarts';
import type { JobKind, RunDetail, RunSummary, ThemeMode } from '../types/api';
import { EChartBox } from '../components/EChartBox';
import { RunPickerBar } from '../components/RunPickerBar';
import { EmptyArtifactState } from '../components/EmptyArtifactState';
import { axisStyle, baseChartOption, PALETTE } from '../theme/echartsTheme';
import { fmtInt, fmtNum, fmtPct, fmtSigned } from '../utils/format';

export interface FidelityViewProps {
  runs: RunSummary[];
  selectedRunId: string | null;
  runDetail: RunDetail | null;
  loading: boolean;
  overlayRunId: string | null;
  overlayDetail: RunDetail | null;
  theme: ThemeMode;
  onSelectRun: (runId: string) => void;
  onSelectOverlay: (runId: string | null) => void;
  onOpenCompare: (baselineId: string, candidateId: string) => void;
  onLaunchJobKind: (kind: JobKind) => void;
}

export function FidelityView({
  runs,
  selectedRunId,
  runDetail,
  loading,
  overlayRunId,
  overlayDetail,
  theme,
  onSelectRun,
  onSelectOverlay,
  onOpenCompare,
  onLaunchJobKind,
}: FidelityViewProps) {
  const [selectedFlipIdx, setSelectedFlipIdx] = useState<number>(0);

  const klDomains = runDetail?.artifacts.kl_domains;
  const baseKlDomains = overlayDetail?.artifacts.kl_domains;
  const klEcdf = runDetail?.artifacts.kl_ecdf;
  const baseKlEcdf = overlayDetail?.artifacts.kl_ecdf;
  const flips = runDetail?.artifacts.worst_token_flips;
  const cal = runDetail?.artifacts.calibration_ece;
  const hist = runDetail?.artifacts.reasoning_hist;

  const domainBarOption = useMemo<EChartsOption | null>(() => {
    if (!klDomains?.domains?.length) return null;
    const labels = klDomains.domains.map((d) => d.domain);
    const series: EChartsOption['series'] = [
      {
        name: 'KL Fwd (mean)',
        type: 'bar',
        data: klDomains.domains.map((d) => d.kl_fwd_mean),
        itemStyle: { color: PALETTE.cyan, borderRadius: [3, 3, 0, 0] },
      },
      {
        name: 'KL Rev (mean)',
        type: 'bar',
        data: klDomains.domains.map((d) => d.kl_rev_mean),
        itemStyle: { color: PALETTE.violet, borderRadius: [3, 3, 0, 0] },
      },
      {
        name: 'JSD (mean)',
        type: 'bar',
        data: klDomains.domains.map((d) => d.jsd_mean),
        itemStyle: { color: PALETTE.emerald, borderRadius: [3, 3, 0, 0] },
      },
      {
        name: 'ΔNLL',
        type: 'bar',
        data: klDomains.domains.map((d) => d.delta_nll),
        itemStyle: { color: PALETTE.amber, borderRadius: [3, 3, 0, 0] },
      },
    ];
    if (baseKlDomains?.domains?.length) {
      const bMap = new Map(baseKlDomains.domains.map((d) => [d.domain, d.kl_fwd_mean]));
      series.push({
        name: 'Overlay Baseline KL Fwd',
        type: 'line',
        data: labels.map((l) => bMap.get(l) ?? null),
        itemStyle: { color: PALETTE.rose },
        lineStyle: { type: 'dashed', width: 2 },
        symbolSize: 7,
      });
    }
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'category', data: labels, ...axisStyle(theme) },
      yAxis: { type: 'value', ...axisStyle(theme, 'nats') },
      series,
    };
  }, [klDomains, baseKlDomains, theme]);

  const ecdfOption = useMemo<EChartsOption | null>(() => {
    if (!klEcdf?.x_kl?.length) return null;
    const pts = klEcdf.x_kl.map((x, i) => [x, klEcdf.y_cdf[i] ?? 0]);
    const series: EChartsOption['series'] = [
      {
        name: 'Candidate KL ECDF',
        type: 'line',
        showSymbol: false,
        data: pts,
        lineStyle: { color: PALETTE.cyan, width: 2.2 },
        areaStyle: { color: 'rgba(34, 211, 238, 0.12)' },
        markLine: {
          symbol: 'none',
          label: { fontSize: 11, formatter: '{b}: {c}' },
          data: [
            { xAxis: klEcdf.p50, name: 'p50', lineStyle: { color: PALETTE.emerald, type: 'dashed' } },
            { xAxis: klEcdf.p95, name: 'p95', lineStyle: { color: PALETTE.amber, type: 'dashed' } },
            { xAxis: klEcdf.p99, name: 'p99', lineStyle: { color: PALETTE.rose, type: 'dashed' } },
          ],
        },
      },
    ];
    if (baseKlEcdf?.x_kl?.length) {
      series.push({
        name: 'Overlay Baseline ECDF',
        type: 'line',
        showSymbol: false,
        data: baseKlEcdf.x_kl.map((x, i) => [x, baseKlEcdf.y_cdf[i] ?? 0]),
        lineStyle: { color: PALETTE.violet, width: 1.8, type: 'dashed' },
      });
    }
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'value', ...axisStyle(theme, 'Token Forward KL (nats)') },
      yAxis: { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Cumulative Fraction') },
      series,
    };
  }, [klEcdf, baseKlEcdf, theme]);

  const activeFlip = flips && flips.length > 0 ? flips[Math.min(selectedFlipIdx, flips.length - 1)] : null;

  const flipCompareOption = useMemo<EChartsOption | null>(() => {
    if (!activeFlip) return null;
    const tokens = Array.from(
      new Set([
        ...activeFlip.base_top5.map((t) => t.token),
        ...activeFlip.cand_top5.map((t) => t.token),
      ]),
    );
    const bMap = new Map(activeFlip.base_top5.map((t) => [t.token, t.prob]));
    const cMap = new Map(activeFlip.cand_top5.map((t) => [t.token, t.prob]));
    return {
      ...baseChartOption(theme),
      grid: { left: 100, right: 20, top: 34, bottom: 28 },
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Probability') },
      yAxis: { type: 'category', inverse: true, data: tokens, ...axisStyle(theme) },
      series: [
        {
          name: 'Base Top-5',
          type: 'bar',
          data: tokens.map((tok) => bMap.get(tok) ?? 0),
          itemStyle: { color: PALETTE.violet, borderRadius: [0, 3, 3, 0] },
        },
        {
          name: 'Candidate Top-5',
          type: 'bar',
          data: tokens.map((tok) => cMap.get(tok) ?? 0),
          itemStyle: { color: PALETTE.cyan, borderRadius: [0, 3, 3, 0] },
        },
      ],
    };
  }, [activeFlip, theme]);

  const eceOption = useMemo<EChartsOption | null>(() => {
    if (!cal?.bins?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Predicted Confidence') },
      yAxis: [
        { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Empirical Accuracy') },
        { type: 'value', ...axisStyle(theme, 'Count'), splitLine: { show: false } },
      ],
      series: [
        {
          name: 'Ideal Calibration (y = x)',
          type: 'line',
          showSymbol: false,
          data: [
            [0, 0],
            [1, 1],
          ],
          lineStyle: { color: PALETTE.slate, type: 'dashed', width: 1.5 },
        },
        {
          name: 'Reliability Curve',
          type: 'line',
          data: cal.bins.map((b) => [b.confidence, b.accuracy]),
          itemStyle: { color: PALETTE.cyan },
          lineStyle: { width: 2.4 },
          symbolSize: 8,
        },
        {
          name: 'Bin Count',
          type: 'bar',
          yAxisIndex: 1,
          barWidth: 14,
          data: cal.bins.map((b) => [b.bin_center, b.count]),
          itemStyle: { color: 'rgba(167, 139, 250, 0.25)', borderRadius: [2, 2, 0, 0] },
        },
      ],
    };
  }, [cal, theme]);

  const thinkHistOption = useMemo<EChartsOption | null>(() => {
    if (!hist?.think_tokens_bins?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: hist.think_tokens_bins.map(String), ...axisStyle(theme, '<think> tokens') },
      yAxis: { type: 'value', ...axisStyle(theme, 'Count') },
      series: [
        {
          name: 'Base',
          type: 'bar',
          data: hist.think_counts_base,
          itemStyle: { color: PALETTE.violet, opacity: 0.72 },
        },
        {
          name: 'Candidate',
          type: 'bar',
          data: hist.think_counts_cand,
          itemStyle: { color: PALETTE.cyan, opacity: 0.85 },
        },
      ],
    };
  }, [hist, theme]);

  const answerHistOption = useMemo<EChartsOption | null>(() => {
    if (!hist?.answer_tokens_bins?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: hist.answer_tokens_bins.map(String), ...axisStyle(theme, 'Answer tokens') },
      yAxis: { type: 'value', ...axisStyle(theme, 'Count') },
      series: [
        {
          name: 'Base',
          type: 'bar',
          data: hist.answer_counts_base,
          itemStyle: { color: PALETTE.violet, opacity: 0.72 },
        },
        {
          name: 'Candidate',
          type: 'bar',
          data: hist.answer_counts_cand,
          itemStyle: { color: PALETTE.emerald, opacity: 0.85 },
        },
      ],
    };
  }, [hist, theme]);

  const entropyHistOption = useMemo<EChartsOption | null>(() => {
    if (!hist?.entropy_bins?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: {
        type: 'category',
        data: hist.entropy_bins.map((v) => v.toFixed(2)),
        ...axisStyle(theme, 'Shannon Entropy (nats)'),
      },
      yAxis: { type: 'value', ...axisStyle(theme, 'Density / Count') },
      series: [
        {
          name: 'Base H(p)',
          type: 'line',
          smooth: true,
          data: hist.entropy_base,
          itemStyle: { color: PALETTE.violet },
          lineStyle: { type: 'dashed', width: 2 },
        },
        {
          name: 'Candidate H(p)',
          type: 'line',
          smooth: true,
          data: hist.entropy_cand,
          itemStyle: { color: PALETTE.amber },
          areaStyle: { color: 'rgba(245, 158, 11, 0.14)' },
        },
      ],
    };
  }, [hist, theme]);

  return (
    <>
      <RunPickerBar
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={onSelectRun}
        runDetail={runDetail}
        loading={loading}
        showOverlayPicker
        overlayRunId={overlayRunId}
        onSelectOverlay={onSelectOverlay}
        onOpenCompare={onOpenCompare}
      />

      <div className="grid-2">
        {domainBarOption && klDomains ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">5-Domain Distribution Divergence</h3>
                <div className="card-subtitle">
                  Teacher-forced Forward KL, Reverse KL, JSD, and ΔNLL across domains
                </div>
              </div>
              <span className="tag-chip mono">{klDomains.domains.length} domains</span>
            </div>
            <EChartBox option={domainBarOption} height={290} />
            <div className="table-wrap" style={{ marginTop: 10 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Domain</th>
                    <th className="num">KL Fwd</th>
                    <th className="num">KL p95</th>
                    <th className="num">ΔNLL</th>
                    <th className="num">Top-1 Flip</th>
                    <th className="num">Top-5 Flip</th>
                    <th className="num">Rank Shift</th>
                    <th className="num">Tokens</th>
                  </tr>
                </thead>
                <tbody>
                  {klDomains.domains.map((d) => (
                    <tr key={d.domain}>
                      <td style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{d.domain}</td>
                      <td className="num">{fmtNum(d.kl_fwd_mean, 4)}</td>
                      <td className="num">{fmtNum(d.kl_fwd_p95, 4)}</td>
                      <td className="num">{fmtSigned(d.delta_nll, 4)}</td>
                      <td className="num">{fmtPct(d.top1_flip_rate, 2)}</td>
                      <td className="num">{fmtPct(d.top5_flip_rate, 2)}</td>
                      <td className="num">{fmtNum(d.rank_shift_mean, 2)}</td>
                      <td className="num">{fmtInt(d.scored_tokens)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="kl_domains"
            title="No 5-Domain KL Artifact in This Run"
            description="Select a run containing kl_domains or launch a teacher-forced KL evaluation."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="kl_eval"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}

        {ecdfOption && klEcdf ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Token-Level Forward KL ECDF</h3>
                <div className="card-subtitle">Empirical cumulative distribution with p50 / p95 / p99 markers</div>
              </div>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">p50</span>
                <span className="metric-pill-val">{fmtNum(klEcdf.p50, 5)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">p95</span>
                <span className="metric-pill-val">{fmtNum(klEcdf.p95, 5)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">p99</span>
                <span className="metric-pill-val">{fmtNum(klEcdf.p99, 5)}</span>
              </div>
            </div>
            <EChartBox option={ecdfOption} height={330} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="kl_ecdf"
            title="No KL ECDF Artifact in This Run"
            description="Select a run containing kl_ecdf to inspect p50/p95/p99 divergence tails."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="kl_eval"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}
      </div>

      {flips && flips.length > 0 ? (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Worst-KL &amp; Top-1 Flip Inspector</h3>
              <div className="card-subtitle">
                Click any token row to inspect its context tail and Base Top-5 vs Candidate Top-5 probabilities.
              </div>
            </div>
            <span className="tag-chip mono">{flips.length} flagged positions</span>
          </div>

          <div className="grid-2">
            <div className="table-wrap" style={{ maxHeight: 360, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Prompt / Pos</th>
                    <th>Domain</th>
                    <th>Target</th>
                    <th className="num">KL (nats)</th>
                    <th>Base #1 → Cand #1</th>
                  </tr>
                </thead>
                <tbody>
                  {flips.map((f, idx) => (
                    <tr
                      key={`${f.prompt_id}-${f.position}-${idx}`}
                      className={`clickable ${idx === selectedFlipIdx ? 'selected-row' : ''}`}
                      onClick={() => setSelectedFlipIdx(idx)}
                    >
                      <td className="mono">
                        {f.prompt_id} @{f.position}
                      </td>
                      <td>
                        <span className="tag-chip">{f.domain}</span>
                      </td>
                      <td className="mono">{JSON.stringify(f.target_token)}</td>
                      <td className="num">{fmtNum(f.kl_nats, 4)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>
                        {f.base_top5[0]?.token ?? '—'} → {f.cand_top5[0]?.token ?? '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {activeFlip && flipCompareOption && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div>
                  <div className="kpi-label" style={{ marginBottom: 4 }}>
                    Context Window Tail ({activeFlip.prompt_id} • pos {activeFlip.position} • target{' '}
                    <code className="mono">{JSON.stringify(activeFlip.target_token)}</code>)
                  </div>
                  <div className="context-box">{activeFlip.context_tail}</div>
                </div>
                <EChartBox option={flipCompareOption} height={240} />
              </div>
            )}
          </div>
        </div>
      ) : (
        <EmptyArtifactState
          artifactKey="worst_token_flips"
          title="No Worst-KL Token Flips in This Run"
          description="Select a run with worst_token_flips to inspect top-5 probability shifts at high-divergence positions."
          runs={runs}
          onSelectRun={onSelectRun}
          suggestedJobKind="kl_eval"
          onLaunchJobKind={onLaunchJobKind}
        />
      )}

      <div className="grid-2">
        {eceOption && cal ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Decision Calibration &amp; ECE Reliability</h3>
                <div className="card-subtitle">Zero-token Raw vs PMI decision probabilities against ideal diagonal</div>
              </div>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">ECE</span>
                <span className="metric-pill-val">{fmtNum(cal.ece, 4)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Brier</span>
                <span className="metric-pill-val">{fmtNum(cal.brier, 4)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Raw Acc</span>
                <span className="metric-pill-val">{fmtPct(cal.raw_accuracy, 1)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">PMI Acc</span>
                <span className="metric-pill-val">{fmtPct(cal.pmi_accuracy, 1)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Valid Mass</span>
                <span className="metric-pill-val">{fmtPct(cal.valid_mass_mean, 2)}</span>
              </div>
            </div>
            <EChartBox option={eceOption} height={290} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="calibration_ece"
            title="No ECE Calibration Artifact in This Run"
            description="Pick a run with calibration_ece or launch decision_calibration to inspect Raw vs PMI reliability."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="decision_calibration"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}

        {hist ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Reasoning Hygiene, Length &amp; Entropy</h3>
                <div className="card-subtitle">&lt;think&gt; length, answer length, and Shannon entropy distributions</div>
              </div>
              <div className="toolbar-row">
                <span className="tag-chip mono">CJK: {hist.cjk_count}</span>
                <span className="tag-chip mono">Loops: {hist.loop_count}</span>
              </div>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {thinkHistOption && <EChartBox option={thinkHistOption} height={155} />}
              {answerHistOption && <EChartBox option={answerHistOption} height={155} />}
              {entropyHistOption && <EChartBox option={entropyHistOption} height={165} />}
            </div>
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="reasoning_hist"
            title="No Reasoning Histogram Artifact in This Run"
            description="Pick a run with reasoning_hist to compare <think> token budgets, answer lengths, entropy, and CJK/loop counts."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="kl_eval"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}
      </div>
    </>
  );
}
