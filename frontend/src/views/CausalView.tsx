import { useMemo } from 'react';
import type { EChartsOption } from 'echarts';
import type { JobKind, RunDetail, RunSummary, ThemeMode } from '../types/api';
import { EChartBox } from '../components/EChartBox';
import { RunPickerBar } from '../components/RunPickerBar';
import { EmptyArtifactState } from '../components/EmptyArtifactState';
import { axisStyle, baseChartOption, getChartTokens, PALETTE } from '../theme/echartsTheme';
import { escapeHtml, fmtNum, fmtPct, fmtSigned } from '../utils/format';

export interface CausalViewProps {
  runs: RunSummary[];
  selectedRunId: string | null;
  runDetail: RunDetail | null;
  loading: boolean;
  theme: ThemeMode;
  onSelectRun: (runId: string) => void;
  onLaunchJobKind: (kind: JobKind) => void;
}

export function CausalView({
  runs,
  selectedRunId,
  runDetail,
  loading,
  theme,
  onSelectRun,
  onLaunchJobKind,
}: CausalViewProps) {
  const swap = runDetail?.artifacts.causal_swap;
  const dla = runDetail?.artifacts.dla_waterfall;
  const lens = runDetail?.artifacts.logit_lens;
  const knockout = runDetail?.artifacts.knockout;
  const holdout = runDetail?.artifacts.steering_holdout;

  const swapOption = useMemo<EChartsOption | null>(() => {
    if (!swap?.layers?.length || !swap.tokens?.length || !swap.scores?.length) return null;
    const cells: [number, number, number][] = [];
    let minV = 0;
    let maxV = 1;
    for (let li = 0; li < swap.layers.length; li += 1) {
      const row = swap.scores[li] ?? [];
      for (let ti = 0; ti < swap.tokens.length; ti += 1) {
        const val = row[ti];
        if (typeof val === 'number' && Number.isFinite(val)) {
          const rounded = Number(val.toFixed(4));
          cells.push([ti, li, rounded]);
          if (rounded < minV) minV = rounded;
          if (rounded > maxV) maxV = rounded;
        }
      }
    }
    const tokens = getChartTokens(theme);
    return {
      ...baseChartOption(theme),
      grid: { left: 54, right: 64, top: 20, bottom: 56 },
      tooltip: {
        ...baseChartOption(theme).tooltip,
        position: 'top',
        formatter: (params: unknown) => {
          const p = params as { value: [number, number, number] };
          const tok = swap.tokens[p.value[0]] ?? '';
          const layer = swap.layers[p.value[1]];
          return `L${layer} • pos ${p.value[0]} (${escapeHtml(JSON.stringify(tok))})<br/>Recovery: <b>${p.value[2]}</b>`;
        },
      },
      xAxis: {
        type: 'category',
        data: swap.tokens.map((t, i) => `${i}:${t.slice(0, 8)}`),
        ...axisStyle(theme, 'Token Position'),
        axisLabel: { ...axisStyle(theme).axisLabel, rotate: 32 },
        splitArea: { show: true },
      },
      yAxis: {
        type: 'category',
        data: swap.layers.map((l) => `L${l}`),
        ...axisStyle(theme, 'Layer'),
        splitArea: { show: true },
      },
      visualMap: {
        min: minV,
        max: maxV,
        calculable: true,
        orient: 'vertical',
        right: 4,
        top: 'center',
        textStyle: { color: tokens.muted, fontSize: 11 },
        inRange: { color: tokens.heatmapSequential },
      },
      series: [
        {
          name: 'Patch Recovery',
          type: 'heatmap',
          data: cells,
          emphasis: { itemStyle: { borderColor: PALETTE.cyan, borderWidth: 1.5 } },
        },
      ],
    };
  }, [swap, theme]);

  const dlaOption = useMemo<EChartsOption | null>(() => {
    if (!dla?.layers?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'category', data: dla.layers.map((l) => `L${l}`), ...axisStyle(theme, 'Layer') },
      yAxis: { type: 'value', ...axisStyle(theme, 'Logit Attribution Δ') },
      series: [
        {
          name: 'Base Δ',
          type: 'bar',
          data: dla.base_delta,
          itemStyle: { color: PALETTE.violet, opacity: 0.75 },
        },
        {
          name: 'Candidate Δ',
          type: 'bar',
          data: dla.cand_delta,
          itemStyle: { color: PALETTE.cyan, opacity: 0.85 },
        },
        {
          name: 'Diff (Cand − Base)',
          type: 'line',
          data: dla.diff_delta,
          itemStyle: { color: PALETTE.amber },
          lineStyle: { width: 2.2 },
          symbolSize: 6,
        },
      ],
    };
  }, [dla, theme]);

  const logitLensOption = useMemo<EChartsOption | null>(() => {
    if (!lens?.layers?.length || !lens.tokens?.length || !lens.target_probs?.length) return null;
    const cells: [number, number, number][] = [];
    for (let li = 0; li < lens.layers.length; li += 1) {
      const row = lens.target_probs[li] ?? [];
      for (let ti = 0; ti < lens.tokens.length; ti += 1) {
        const val = row[ti];
        if (typeof val === 'number' && Number.isFinite(val)) {
          cells.push([ti, li, Number(val.toFixed(4))]);
        }
      }
    }
    const tokens = getChartTokens(theme);
    const showCellLabels = lens.layers.length <= 16 && lens.tokens.length <= 12;
    return {
      ...baseChartOption(theme),
      grid: { left: 54, right: 64, top: 20, bottom: 54 },
      tooltip: {
        ...baseChartOption(theme).tooltip,
        position: 'top',
        formatter: (params: unknown) => {
          const p = params as { value: [number, number, number] };
          const ti = p.value[0];
          const li = p.value[1];
          const topTok = lens.top_tokens?.[li]?.[ti] ?? '—';
          return `L${lens.layers[li]} • pos ${ti} (${escapeHtml(JSON.stringify(lens.tokens[ti]))})<br/>Top-1: <b>${escapeHtml(JSON.stringify(topTok))}</b><br/>Target P: <b>${(p.value[2] * 100).toFixed(2)}%</b>`;
        },
      },
      xAxis: {
        type: 'category',
        data: lens.tokens.map((t, i) => `${i}:${t.slice(0, 8)}`),
        ...axisStyle(theme, 'Position'),
        axisLabel: { ...axisStyle(theme).axisLabel, rotate: 30 },
        splitArea: { show: true },
      },
      yAxis: {
        type: 'category',
        data: lens.layers.map((l) => `L${l}`),
        ...axisStyle(theme, 'Layer'),
        splitArea: { show: true },
      },
      visualMap: {
        min: 0,
        max: 1,
        calculable: true,
        orient: 'vertical',
        right: 4,
        top: 'center',
        textStyle: { color: tokens.muted, fontSize: 11 },
        inRange: { color: tokens.heatmapSequential },
      },
      series: [
        {
          name: 'Logit Lens P(target)',
          type: 'heatmap',
          data: cells,
          label: {
            show: showCellLabels,
            fontSize: 10,
            color: tokens.text,
            formatter: (params: unknown) => {
              const p = params as { value: [number, number, number] };
              const tok = lens.top_tokens?.[p.value[1]]?.[p.value[0]] ?? '';
              return tok.trim().slice(0, 6);
            },
          },
        },
      ],
    };
  }, [lens, theme]);

  const knockoutOption = useMemo<EChartsOption | null>(() => {
    if (!knockout) return null;
    const bandLo = knockout.random_mean - 2 * knockout.random_std;
    const bandHi = knockout.random_mean + 2 * knockout.random_std;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'item' },
      xAxis: {
        type: 'category',
        data: ['Target Direction', 'Random Orthogonal Controls'],
        ...axisStyle(theme),
      },
      yAxis: { type: 'value', ...axisStyle(theme, 'ΔNLL (nats)') },
      series: [
        {
          name: 'Target / Control Mean',
          type: 'bar',
          barWidth: 52,
          data: [
            { value: knockout.target_delta_nll, itemStyle: { color: PALETTE.cyan, borderRadius: [4, 4, 0, 0] } },
            { value: knockout.random_mean, itemStyle: { color: PALETTE.slate, opacity: 0.55, borderRadius: [4, 4, 0, 0] } },
          ],
          markArea: {
            silent: true,
            itemStyle: { color: 'rgba(148, 163, 184, 0.16)', borderColor: PALETTE.slate, borderType: 'dashed', borderWidth: 1 },
            label: { show: true, position: 'insideRight', formatter: 'Random Mean ± 2σ', fontSize: 11 },
            data: [[{ yAxis: bandLo }, { yAxis: bandHi }]],
          },
        },
        {
          name: 'Random Seed Samples',
          type: 'scatter',
          symbolSize: 9,
          itemStyle: { color: PALETTE.amber, borderColor: '#0f172a', borderWidth: 1 },
          data: knockout.random_samples.map((v) => ['Random Orthogonal Controls', v]),
        },
      ],
    };
  }, [knockout, theme]);

  const holdoutOption = useMemo<EChartsOption | null>(() => {
    if (!holdout) return null;
    return {
      ...baseChartOption(theme),
      grid: { left: 110, right: 26, top: 24, bottom: 28 },
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis', axisPointer: { type: 'shadow' } },
      xAxis: { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Score (0–1)') },
      yAxis: {
        type: 'category',
        data: ['Train ROC-AUC', 'Holdout ROC-AUC'],
        ...axisStyle(theme),
      },
      series: [
        {
          name: 'ROC-AUC',
          type: 'bar',
          barWidth: 24,
          data: [
            { value: holdout.train_auc, itemStyle: { color: PALETTE.violet, borderRadius: [0, 4, 4, 0] } },
            { value: holdout.holdout_auc, itemStyle: { color: PALETTE.emerald, borderRadius: [0, 4, 4, 0] } },
          ],
          label: { show: true, position: 'right', formatter: '{c}' },
        },
      ],
    };
  }, [holdout, theme]);

  return (
    <>
      <RunPickerBar
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={onSelectRun}
        runDetail={runDetail}
        loading={loading}
      />

      <div className="grid-2">
        {swap && swapOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">2D FULL Activation Patching (Causal Swap)</h3>
                <div className="card-subtitle">
                  Layer × Token Position logit-difference recovery ({swap.mode} mode)
                </div>
              </div>
              <span className="badge badge-info mono">
                Peak: L{swap.peak_layer} @ pos {swap.peak_pos} ({fmtPct(swap.peak_recovery, 1)})
              </span>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Baseline Logit Diff</span>
                <span className="metric-pill-val">{fmtSigned(swap.baseline_logit_diff, 3)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Corrupted Logit Diff</span>
                <span className="metric-pill-val">{fmtSigned(swap.corrupted_logit_diff, 3)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Peak Recovery</span>
                <span className="metric-pill-val">{fmtPct(swap.peak_recovery, 1)}</span>
              </div>
            </div>
            <EChartBox option={swapOption} height={320} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="causal_swap"
            title="No Causal Swap Artifact in This Run"
            description="Pick a run containing causal_swap or launch a matched-norm knockout causal check from Experiment Launcher."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="knockout"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}

        {dla && dlaOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Base-vs-LoRA Differential Logit Attribution (DLA)</h3>
                <div className="card-subtitle">Layer-wise contribution to target vs foil logit difference</div>
              </div>
              <div className="toolbar-row">
                <span className="tag-chip mono">target: {JSON.stringify(dla.target_token)}</span>
                <span className="tag-chip mono">foil: {JSON.stringify(dla.foil_token)}</span>
              </div>
            </div>
            <EChartBox option={dlaOption} height={360} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="dla_waterfall"
            title="No Differential Logit Attribution Artifact in This Run"
            description="Pick a run containing dla_waterfall to compare base vs candidate layer-wise logit attribution."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}
      </div>

      {lens && logitLensOption ? (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">2D Logit Lens Probability Grid</h3>
              <div className="card-subtitle">
                Intermediate residual unembedding probability P(target) across Layer × Token (hover cells for Top-1 token)
              </div>
            </div>
          </div>
          <EChartBox option={logitLensOption} height={320} />
        </div>
      ) : (
        <EmptyArtifactState
          artifactKey="logit_lens"
          title="No Logit Lens Artifact in This Run"
          description="Pick a run containing logit_lens to inspect layer-by-layer token emergence."
          runs={runs}
          onSelectRun={onSelectRun}
        />
      )}

      <div className="grid-2">
        {knockout && knockoutOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Matched-Norm Random Knockout Control</h3>
                <div className="card-subtitle">
                  {knockout.target_name} @ L{knockout.layer} vs {knockout.n_seeds} matched-norm orthogonal random controls
                </div>
              </div>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Target ΔNLL</span>
                <span className="metric-pill-val">{fmtNum(knockout.target_delta_nll, 4)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Random Mean ± σ</span>
                <span className="metric-pill-val">
                  {fmtNum(knockout.random_mean, 4)} ± {fmtNum(knockout.random_std, 4)}
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Causal Ratio</span>
                <span className="metric-pill-val">{fmtNum(knockout.causal_ratio, 2)}×</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Z-Score</span>
                <span className="metric-pill-val">{fmtNum(knockout.z_score, 2)}σ</span>
              </div>
            </div>
            <EChartBox option={knockoutOption} height={270} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="knockout"
            title="No Matched-Norm Knockout Artifact in This Run"
            description="Pick a run with knockout or launch knockout to test directional causality against orthogonal controls."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="knockout"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}

        {holdout && holdoutOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Held-Out Steering Validation</h3>
                <div className="card-subtitle">
                  Concept: <strong className="mono">{holdout.concept_name}</strong> @ L{holdout.layer} (train n={holdout.n_train}, holdout n={holdout.n_holdout})
                </div>
              </div>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Train AUC</span>
                <span className="metric-pill-val">{fmtNum(holdout.train_auc, 4)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Holdout AUC</span>
                <span className="metric-pill-val">{fmtNum(holdout.holdout_auc, 4)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Holdout Cohen&apos;s d</span>
                <span className="metric-pill-val">{fmtNum(holdout.holdout_cohens_d, 3)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Collateral Anchor KL</span>
                <span className="metric-pill-val">{fmtNum(holdout.collateral_anchor_kl, 5)}</span>
              </div>
            </div>
            <EChartBox option={holdoutOption} height={190} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="steering_holdout"
            title="No Held-Out Steering Validation Artifact in This Run"
            description="Pick a run containing steering_holdout to inspect train/holdout ROC-AUC, Cohen's d, and collateral KL."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}
      </div>
    </>
  );
}
