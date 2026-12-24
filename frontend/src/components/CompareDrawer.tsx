import { useEffect, useMemo, useState } from 'react';
import { ArrowLeftRight, X } from 'lucide-react';
import type { EChartsOption } from 'echarts';
import { compareRuns } from '../api/client';
import type { CompareResponse, ThemeMode } from '../types/api';
import { DirectionBadge, GateStatusBadge, OverallGateBadge } from './GateBadge';
import { EChartBox } from './EChartBox';
import { axisStyle, baseChartOption, PALETTE } from '../theme/echartsTheme';
import { fmtNum, fmtSigned, humanizeKey, shortId } from '../utils/format';

export interface CompareDrawerProps {
  baselineId: string | null;
  candidateId: string | null;
  theme: ThemeMode;
  onClose: () => void;
  onSwap: () => void;
}

export function CompareDrawer({
  baselineId,
  candidateId,
  theme,
  onClose,
  onSwap,
}: CompareDrawerProps) {
  const [data, setData] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!baselineId || !candidateId) return;
    let active = true;
    setLoading(true);
    setError(null);
    compareRuns(baselineId, candidateId)
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [baselineId, candidateId]);

  const overlayChart = useMemo<EChartsOption | null>(() => {
    if (!data) return null;
    const klOverlay = data.artifact_overlays?.kl_domains;
    if (klOverlay?.baseline?.domains?.length || klOverlay?.candidate?.domains?.length) {
      const baseDomains = klOverlay.baseline?.domains ?? [];
      const candDomains = klOverlay.candidate?.domains ?? [];
      const names = Array.from(
        new Set([...baseDomains.map((d) => d.domain), ...candDomains.map((d) => d.domain)]),
      );
      const bMap = new Map(baseDomains.map((d) => [d.domain, d.kl_fwd_mean]));
      const cMap = new Map(candDomains.map((d) => [d.domain, d.kl_fwd_mean]));
      return {
        ...baseChartOption(theme),
        tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
        xAxis: { type: 'category', data: names, ...axisStyle(theme) },
        yAxis: { type: 'value', ...axisStyle(theme, 'KL Fwd (nats)') },
        series: [
          {
            name: 'Baseline',
            type: 'bar',
            data: names.map((n) => bMap.get(n) ?? null),
            itemStyle: { color: PALETTE.violet, borderRadius: [3, 3, 0, 0] },
          },
          {
            name: 'Candidate',
            type: 'bar',
            data: names.map((n) => cMap.get(n) ?? null),
            itemStyle: { color: PALETTE.cyan, borderRadius: [3, 3, 0, 0] },
          },
        ],
      };
    }

    const dsparkOverlay = data.artifact_overlays?.dspark_depth;
    if (dsparkOverlay?.baseline?.depths?.length || dsparkOverlay?.candidate?.depths?.length) {
      const depths = dsparkOverlay.candidate?.depths ?? dsparkOverlay.baseline?.depths ?? [];
      return {
        ...baseChartOption(theme),
        tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
        xAxis: { type: 'category', data: depths.map((k) => `k=${k}`), ...axisStyle(theme) },
        yAxis: { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'p_accept (Code)') },
        series: [
          {
            name: 'Baseline Code',
            type: 'line',
            data: dsparkOverlay.baseline?.cand_code ?? dsparkOverlay.baseline?.base_code ?? [],
            itemStyle: { color: PALETTE.violet },
            lineStyle: { type: 'dashed' },
          },
          {
            name: 'Candidate Code',
            type: 'line',
            data: dsparkOverlay.candidate?.cand_code ?? [],
            itemStyle: { color: PALETTE.cyan },
          },
        ],
      };
    }
    return null;
  }, [data, theme]);

  if (!baselineId || !candidateId) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <h2 className="card-title">Side-by-Side Run Comparison</h2>
            <div className="card-subtitle mono">
              {shortId(baselineId, 32)} → {shortId(candidateId, 32)}
            </div>
          </div>
          <div className="toolbar-row">
            <button type="button" className="btn btn-sm" onClick={onSwap} title="Swap baseline and candidate">
              <ArrowLeftRight size={13} />
              Swap
            </button>
            <button type="button" className="btn btn-sm btn-ghost" onClick={onClose} aria-label="Close comparison drawer">
              <X size={15} />
            </button>
          </div>
        </div>

        <div className="drawer-body">
          {loading && <div className="badge badge-info">Computing paired comparison…</div>}
          {error && <div className="banner-error">{error}</div>}

          {data && !loading && (
            <>
              <div className="grid-2">
                <div className="card" style={{ padding: 12 }}>
                  <div className="kpi-label">Baseline (A)</div>
                  <div style={{ fontWeight: 600, marginTop: 3 }}>{data.baseline.title}</div>
                  <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                    {data.baseline.run_id}
                  </div>
                  <div className="toolbar-row" style={{ marginTop: 8 }}>
                    <span className="tag-chip">{data.baseline.campaign}</span>
                    <span className="tag-chip mono">{data.baseline.target.hardware_class}</span>
                    <OverallGateBadge
                      overallPass={data.baseline.gates.overall_pass}
                      passedCount={data.baseline.gates.passed_count}
                      failedCount={data.baseline.gates.failed_count}
                      warnCount={data.baseline.gates.warn_count}
                    />
                  </div>
                </div>

                <div className="card" style={{ padding: 12 }}>
                  <div className="kpi-label">Candidate (B)</div>
                  <div style={{ fontWeight: 600, marginTop: 3 }}>{data.candidate.title}</div>
                  <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                    {data.candidate.run_id}
                  </div>
                  <div className="toolbar-row" style={{ marginTop: 8 }}>
                    <span className="tag-chip">{data.candidate.campaign}</span>
                    <span className="tag-chip mono">{data.candidate.target.hardware_class}</span>
                    <OverallGateBadge
                      overallPass={data.candidate.gates.overall_pass}
                      passedCount={data.candidate.gates.passed_count}
                      failedCount={data.candidate.gates.failed_count}
                      warnCount={data.candidate.gates.warn_count}
                    />
                  </div>
                </div>
              </div>

              {data.paired_stats && (
                <div className="card" style={{ padding: 12 }}>
                  <div className="card-header" style={{ marginBottom: 8 }}>
                    <h3 className="card-title">Paired Statistical Significance</h3>
                    <span className={`badge ${data.paired_stats.significant ? 'badge-info' : 'badge-skip'}`}>
                      {data.paired_stats.significant ? 'CI excludes 0' : 'CI overlaps 0'}
                    </span>
                  </div>
                  <div className="metric-strip" style={{ marginBottom: 0 }}>
                    <div className="metric-pill">
                      <span className="metric-pill-label">McNemar Exact p</span>
                      <span className="metric-pill-val">{fmtNum(data.paired_stats.mcnemar_p, 5)}</span>
                    </div>
                    <div className="metric-pill">
                      <span className="metric-pill-label">Discordant (b / c)</span>
                      <span className="metric-pill-val">
                        {data.paired_stats.mcnemar_b} / {data.paired_stats.mcnemar_c}
                      </span>
                    </div>
                    <div className="metric-pill">
                      <span className="metric-pill-label">Bootstrap Δ Mean</span>
                      <span className="metric-pill-val">
                        {fmtSigned(data.paired_stats.bootstrap_mean_diff, 4)}
                      </span>
                    </div>
                    <div className="metric-pill">
                      <span className="metric-pill-label">Bootstrap 95% CI</span>
                      <span className="metric-pill-val">
                        [{fmtNum(data.paired_stats.bootstrap_ci95[0], 4)},{' '}
                        {fmtNum(data.paired_stats.bootstrap_ci95[1], 4)}]
                      </span>
                    </div>
                    <div className="metric-pill">
                      <span className="metric-pill-label">Paired Items (n)</span>
                      <span className="metric-pill-val">{data.paired_stats.n_paired}</span>
                    </div>
                  </div>
                </div>
              )}

              <div className="card" style={{ padding: 12 }}>
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <h3 className="card-title">Metric Deltas (Candidate − Baseline)</h3>
                  <span className="tag-chip mono">{data.metric_deltas.length} shared numeric metrics</span>
                </div>
                {data.metric_deltas.length === 0 ? (
                  <div className="card-subtitle">No overlapping numeric summary metrics between these runs.</div>
                ) : (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Metric</th>
                          <th className="num">Baseline</th>
                          <th className="num">Candidate</th>
                          <th className="num">Delta</th>
                          <th className="num">% Delta</th>
                          <th>Direction</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.metric_deltas.map((row) => (
                          <tr key={row.metric}>
                            <td>
                              <div>{humanizeKey(row.metric)}</div>
                              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                                {row.metric}
                              </div>
                            </td>
                            <td className="num">{fmtNum(row.baseline, 4)}</td>
                            <td className="num">{fmtNum(row.candidate, 4)}</td>
                            <td className={`num delta-${row.direction}`}>{fmtSigned(row.delta, 4)}</td>
                            <td className={`num delta-${row.direction}`}>
                              {row.pct_delta !== null ? `${row.pct_delta > 0 ? '+' : ''}${row.pct_delta.toFixed(2)}%` : '—'}
                            </td>
                            <td>
                              <DirectionBadge direction={row.direction} />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="card" style={{ padding: 12 }}>
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <h3 className="card-title">Hard Gate Changes</h3>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Gate Check</th>
                        <th>Baseline</th>
                        <th>Candidate</th>
                        <th>Changed</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.gate_changes.map((g) => (
                        <tr key={g.name} className={g.changed ? 'selected-row' : undefined}>
                          <td className="mono">{g.name}</td>
                          <td>
                            <GateStatusBadge status={g.baseline_status} />
                          </td>
                          <td>
                            <GateStatusBadge status={g.candidate_status} />
                          </td>
                          <td>{g.changed ? <span className="badge badge-warn">CHANGED</span> : <span className="tag-chip">Same</span>}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {overlayChart && (
                <div className="card" style={{ padding: 12 }}>
                  <div className="card-header" style={{ marginBottom: 4 }}>
                    <h3 className="card-title">Artifact Overlay Preview</h3>
                  </div>
                  <EChartBox option={overlayChart} height={240} />
                </div>
              )}
            </>
          )}
        </div>
      </aside>
    </div>
  );
}
