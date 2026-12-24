import { useMemo, useState } from 'react';
import { RefreshCw, Radio, CheckCircle2, XCircle } from 'lucide-react';
import type { EChartsOption } from 'echarts';
import { probeTarget } from '../api/client';
import type {
  JobKind,
  RunDetail,
  RunSummary,
  TargetDescriptor,
  TargetProbeResponse,
  ThemeMode,
} from '../types/api';
import { EChartBox } from '../components/EChartBox';
import { RunPickerBar } from '../components/RunPickerBar';
import { EmptyArtifactState } from '../components/EmptyArtifactState';
import { axisStyle, baseChartOption, getChartTokens, PALETTE } from '../theme/echartsTheme';
import { escapeHtml, fmtCompact, fmtMs, fmtNum, fmtPct, fmtSigned } from '../utils/format';

export interface SurgeryViewProps {
  runs: RunSummary[];
  targets: TargetDescriptor[];
  selectedRunId: string | null;
  runDetail: RunDetail | null;
  loading: boolean;
  theme: ThemeMode;
  onSelectRun: (runId: string) => void;
  onLaunchJobKind: (kind: JobKind) => void;
}

export function SurgeryView({
  runs,
  targets,
  selectedRunId,
  runDetail,
  loading,
  theme,
  onSelectRun,
  onLaunchJobKind,
}: SurgeryViewProps) {
  const [heatmapMetric, setHeatmapMetric] = useState<'norm' | 'erank'>('norm');
  const [driftMode, setDriftMode] = useState<'rel_l2' | 'cosine' | 'rms'>('rel_l2');
  const [selectedAlias, setSelectedAlias] = useState<string>(targets[0]?.alias ?? '');
  const [probeData, setProbeData] = useState<TargetProbeResponse | null>(null);
  const [probing, setProbing] = useState(false);
  const [probeError, setProbeError] = useState<string | null>(null);
  const [moduleSearch, setModuleSearch] = useState('');

  const lora = runDetail?.artifacts.lora_svd;
  const drift = runDetail?.artifacts.layer_drift;
  const ortho = runDetail?.artifacts.nx_orthogonality;
  const router = runDetail?.artifacts.moe_router_drift;
  const ccf = runDetail?.artifacts.ccf_preview;

  const effectiveAlias = selectedAlias || targets[0]?.alias || '';

  const handleProbe = async () => {
    if (!effectiveAlias) return;
    setProbing(true);
    setProbeError(null);
    try {
      const res = await probeTarget(effectiveAlias);
      setProbeData(res);
    } catch (err: unknown) {
      setProbeError(err instanceof Error ? err.message : String(err));
    } finally {
      setProbing(false);
    }
  };

  const svdHeatmapOption = useMemo<EChartsOption | null>(() => {
    if (!lora) return null;
    const matrix = heatmapMetric === 'norm' ? lora.norm_matrix : lora.erank_matrix;
    if (!matrix?.length) return null;
    const cells: [number, number, number][] = [];
    let maxVal = 0;
    for (let li = 0; li < lora.layers.length; li += 1) {
      const row = matrix[li] ?? [];
      for (let pi = 0; pi < lora.projections.length; pi += 1) {
        const val = row[pi];
        if (typeof val === 'number' && Number.isFinite(val)) {
          cells.push([li, pi, Number(val.toFixed(4))]);
          if (val > maxVal) maxVal = val;
        }
      }
    }
    const tokens = getChartTokens(theme);
    return {
      ...baseChartOption(theme),
      grid: { left: 112, right: 64, top: 20, bottom: 42 },
      tooltip: {
        ...baseChartOption(theme).tooltip,
        position: 'top',
        formatter: (params: unknown) => {
          const p = params as { value: [number, number, number] };
          const layer = lora.layers[p.value[0]];
          const proj = lora.projections[p.value[1]];
          const label = heatmapMetric === 'norm' ? '||BA||_F' : 'eRank';
          return `L${layer} • ${escapeHtml(proj)}<br/>${label}: <b>${p.value[2]}</b>`;
        },
      },
      xAxis: {
        type: 'category',
        data: lora.layers.map((l) => `L${l}`),
        ...axisStyle(theme, 'Layer'),
        splitArea: { show: true },
      },
      yAxis: {
        type: 'category',
        data: lora.projections,
        ...axisStyle(theme),
        splitArea: { show: true },
      },
      visualMap: {
        min: 0,
        max: maxVal || 1,
        calculable: true,
        orient: 'vertical',
        right: 4,
        top: 'center',
        textStyle: { color: tokens.muted, fontSize: 11 },
        inRange: { color: tokens.heatmapSequential },
      },
      series: [
        {
          name: heatmapMetric === 'norm' ? '||BA||_F' : 'eRank',
          type: 'heatmap',
          data: cells,
          emphasis: { itemStyle: { borderColor: PALETTE.cyan, borderWidth: 1.5 } },
        },
      ],
    };
  }, [lora, heatmapMetric, theme]);

  const layerMaxNormOption = useMemo<EChartsOption | null>(() => {
    if (!lora?.layers?.length || !lora.norm_matrix?.length) return null;
    const perLayerMax = lora.layers.map((_, li) => {
      const vals = (lora.norm_matrix[li] ?? []).filter(
        (v): v is number => typeof v === 'number' && Number.isFinite(v),
      );
      return vals.length ? Math.max(...vals) : 0;
    });
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: lora.layers.map((l) => `L${l}`), ...axisStyle(theme) },
      yAxis: { type: 'value', ...axisStyle(theme, 'Max ||BA||_F') },
      series: [
        {
          name: 'Layer Max ||BA||_F',
          type: 'bar',
          data: perLayerMax,
          itemStyle: { color: PALETTE.cyan, borderRadius: [3, 3, 0, 0] },
          markLine: {
            symbol: 'none',
            label: { formatter: `Saturation Ref: ${lora.saturation_threshold}`, fontSize: 11 },
            lineStyle: { color: PALETTE.amber, type: 'dashed', width: 2 },
            data: [{ yAxis: lora.saturation_threshold }],
          },
        },
      ],
    };
  }, [lora, theme]);

  const screeOption = useMemo<EChartsOption | null>(() => {
    if (!lora?.scree?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: {
        type: 'category',
        data: lora.scree.map((s) => `r${s.rank_idx}`),
        ...axisStyle(theme, 'Singular Value Index'),
      },
      yAxis: [
        { type: 'value', ...axisStyle(theme, 'σ') },
        { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Cum. Energy'), splitLine: { show: false } },
      ],
      series: [
        {
          name: 'Singular Value σ',
          type: 'bar',
          data: lora.scree.map((s) => s.sigma),
          itemStyle: { color: PALETTE.violet, borderRadius: [2, 2, 0, 0] },
        },
        {
          name: 'Cumulative Energy',
          type: 'line',
          yAxisIndex: 1,
          data: lora.scree.map((s) => s.cum_energy),
          itemStyle: { color: PALETTE.emerald },
          lineStyle: { width: 2 },
        },
      ],
    };
  }, [lora, theme]);

  const layerDriftOption = useMemo<EChartsOption | null>(() => {
    if (!drift?.layers?.length) return null;
    const xLabels = drift.layers.map((l) => `L${l}`);
    if (driftMode === 'rel_l2') {
      return {
        ...baseChartOption(theme),
        tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
        xAxis: { type: 'category', data: xLabels, ...axisStyle(theme, 'Layer') },
        yAxis: { type: 'value', ...axisStyle(theme, '||Δh|| / ||h||') },
        series: [
          {
            name: 'Anchor ||Δh||/||h||',
            type: 'line',
            data: drift.anchor_rel_l2,
            itemStyle: { color: PALETTE.violet },
            lineStyle: { width: 2 },
          },
          {
            name: 'Target ||Δh||/||h||',
            type: 'line',
            data: drift.target_rel_l2,
            itemStyle: { color: PALETTE.cyan },
            lineStyle: { width: 2.2 },
          },
        ],
      };
    }
    if (driftMode === 'cosine') {
      return {
        ...baseChartOption(theme),
        tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
        xAxis: { type: 'category', data: xLabels, ...axisStyle(theme, 'Layer') },
        yAxis: { type: 'value', min: 'dataMin', max: 1, ...axisStyle(theme, 'Cosine Similarity') },
        series: [
          {
            name: 'Anchor Cosine',
            type: 'line',
            data: drift.anchor_cosine,
            itemStyle: { color: PALETTE.emerald },
          },
          {
            name: 'Target Cosine',
            type: 'line',
            data: drift.target_cosine,
            itemStyle: { color: PALETTE.amber },
          },
        ],
      };
    }
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: xLabels, ...axisStyle(theme, 'Layer') },
      yAxis: { type: 'value', ...axisStyle(theme, 'RMS Ratio') },
      series: [
        {
          name: 'RMS Ratio (cand / base)',
          type: 'line',
          data: drift.rms_ratio,
          itemStyle: { color: PALETTE.cyan },
          markLine: {
            symbol: 'none',
            lineStyle: { color: PALETTE.slate, type: 'dashed' },
            data: [{ yAxis: 1.0 }],
          },
        },
      ],
    };
  }, [drift, driftMode, theme]);

  const orthoOption = useMemo<EChartsOption | null>(() => {
    if (!ortho?.layers?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: ortho.layers.map((l) => `L${l}`), ...axisStyle(theme) },
      yAxis: [
        { type: 'value', min: -1, max: 1, ...axisStyle(theme, 'cos(v_exec, v_refusal)') },
        { type: 'value', min: 0, ...axisStyle(theme, 'Retained Norm'), splitLine: { show: false } },
      ],
      series: [
        {
          name: 'cos(v_exec, v_refusal)',
          type: 'line',
          data: ortho.cos_exec_refusal,
          itemStyle: { color: PALETTE.rose },
          lineStyle: { width: 2 },
        },
        {
          name: 'Orthogonal Retained Norm',
          type: 'bar',
          yAxisIndex: 1,
          data: ortho.ortho_retained_norm,
          itemStyle: { color: 'rgba(16, 185, 129, 0.55)', borderRadius: [2, 2, 0, 0] },
        },
      ],
    };
  }, [ortho, theme]);

  const routerOption = useMemo<EChartsOption | null>(() => {
    if (!router?.layers?.length) return null;
    return {
      ...baseChartOption(theme),
      tooltip: { ...baseChartOption(theme).tooltip, trigger: 'axis' },
      xAxis: { type: 'category', data: router.layers.map((l) => `L${l}`), ...axisStyle(theme) },
      yAxis: [
        { type: 'value', ...axisStyle(theme, 'Router KL / Flip') },
        { type: 'value', min: 0, max: 1, ...axisStyle(theme, 'Load Gini'), splitLine: { show: false } },
      ],
      series: [
        {
          name: 'Router KL',
          type: 'line',
          data: router.router_kl,
          itemStyle: { color: PALETTE.cyan },
        },
        {
          name: 'Top-K Flip Rate',
          type: 'bar',
          data: router.topk_flip_rate,
          itemStyle: { color: 'rgba(245, 158, 11, 0.5)' },
        },
        {
          name: 'Load Gini (Base)',
          type: 'line',
          yAxisIndex: 1,
          data: router.load_gini_base,
          itemStyle: { color: PALETTE.slate },
          lineStyle: { type: 'dashed' },
        },
        {
          name: 'Load Gini (Cand)',
          type: 'line',
          yAxisIndex: 1,
          data: router.load_gini_cand,
          itemStyle: { color: PALETTE.emerald },
        },
      ],
    };
  }, [router, theme]);

  const filteredModules = useMemo(() => {
    if (!lora?.modules) return [];
    const q = moduleSearch.trim().toLowerCase();
    if (!q) return lora.modules.slice(0, 40);
    return lora.modules
      .filter((m) => `l${m.layer} ${m.projection}`.toLowerCase().includes(q))
      .slice(0, 60);
  }, [lora, moduleSearch]);

  return (
    <>
      <RunPickerBar
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={onSelectRun}
        runDetail={runDetail}
        loading={loading}
      />

      {lora && svdHeatmapOption ? (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Static LoRA SVD &amp; Effective Rank Matrix</h3>
              <div className="card-subtitle">
                Exact thin-QR decomposition of ΔW = scale · (B @ A) across layers &amp; projections
              </div>
            </div>
            <div className="segmented">
              <button
                type="button"
                className={heatmapMetric === 'norm' ? 'active' : ''}
                onClick={() => setHeatmapMetric('norm')}
              >
                ||BA||_F Norm
              </button>
              <button
                type="button"
                className={heatmapMetric === 'erank' ? 'active' : ''}
                onClick={() => setHeatmapMetric('erank')}
              >
                Effective Rank (eRank)
              </button>
            </div>
          </div>

          <div className="metric-strip">
            <div className="metric-pill">
              <span className="metric-pill-label">Adapter</span>
              <span className="metric-pill-val">{lora.adapter_name}</span>
            </div>
            <div className="metric-pill">
              <span className="metric-pill-label">Format / Modules</span>
              <span className="metric-pill-val">
                {lora.format} • {lora.num_modules}
              </span>
            </div>
            <div className="metric-pill">
              <span className="metric-pill-label">Total Params</span>
              <span className="metric-pill-val">{fmtCompact(lora.total_params, 2)}</span>
            </div>
            <div className="metric-pill">
              <span className="metric-pill-label">Global ||ΔW||_F</span>
              <span className="metric-pill-val">{fmtNum(lora.global_frobenius_norm, 4)}</span>
            </div>
            <div className="metric-pill">
              <span className="metric-pill-label">Max ||BA||_F (Ref {lora.saturation_threshold})</span>
              <span className="metric-pill-val">{fmtNum(lora.max_ba_frobenius, 4)}</span>
            </div>
          </div>

          <EChartBox option={svdHeatmapOption} height={310} />

          <div className="grid-2" style={{ marginTop: 14 }}>
            {layerMaxNormOption && (
              <div>
                <div className="kpi-label" style={{ marginBottom: 4 }}>
                  Per-Layer Max ||BA||_F vs Saturation Reference ({lora.saturation_threshold})
                </div>
                <EChartBox option={layerMaxNormOption} height={240} />
              </div>
            )}
            {screeOption && (
              <div>
                <div className="kpi-label" style={{ marginBottom: 4 }}>
                  Singular-Value Scree &amp; Cumulative Energy
                </div>
                <EChartBox option={screeOption} height={240} />
              </div>
            )}
          </div>

          {lora.modules.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <div className="card-header" style={{ marginBottom: 6 }}>
                <span className="kpi-label">Module Spectral Breakdown ({lora.modules.length} total)</span>
                <input
                  type="text"
                  className="input"
                  placeholder="Filter e.g. L32 or wq_b…"
                  value={moduleSearch}
                  onChange={(e) => setModuleSearch(e.target.value)}
                />
              </div>
              <div className="table-wrap" style={{ maxHeight: 240, overflowY: 'auto' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Layer</th>
                      <th>Projection</th>
                      <th className="num">Rank</th>
                      <th className="num">Scale</th>
                      <th className="num">||BA||_F</th>
                      <th className="num">eRank</th>
                      <th className="num">Eff. Ratio</th>
                      <th className="num">Top σ₁</th>
                      <th className="num">Cond κ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredModules.map((m) => (
                      <tr key={`${m.layer}-${m.projection}`}>
                        <td className="mono">L{m.layer}</td>
                        <td className="mono">{m.projection}</td>
                        <td className="num">{m.rank}</td>
                        <td className="num">{fmtNum(m.scale, 2)}</td>
                        <td className="num">{fmtNum(m.frobenius_ba, 4)}</td>
                        <td className="num">{fmtNum(m.erank, 2)}</td>
                        <td className="num">{fmtPct(m.effective_ratio, 1)}</td>
                        <td className="num">{fmtNum(m.top1_sigma, 4)}</td>
                        <td className="num">{fmtNum(m.cond_num, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      ) : (
        <EmptyArtifactState
          artifactKey="lora_svd"
          title="No Static LoRA SVD Artifact in This Run"
          description="Select a run with lora_svd or launch inspect_lora to inspect the 40×8 layer×projection norm & eRank heatmap."
          runs={runs}
          onSelectRun={onSelectRun}
          suggestedJobKind="inspect_lora"
          onLaunchJobKind={onLaunchJobKind}
        />
      )}

      <div className="grid-2">
        {drift && layerDriftOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">L0..39 Layer-Wise Activation Drift</h3>
                <div className="card-subtitle">Anchor vs Target residual drift across transformer depth</div>
              </div>
              <div className="segmented">
                <button
                  type="button"
                  className={driftMode === 'rel_l2' ? 'active' : ''}
                  onClick={() => setDriftMode('rel_l2')}
                >
                  ||Δh||/||h||
                </button>
                <button
                  type="button"
                  className={driftMode === 'cosine' ? 'active' : ''}
                  onClick={() => setDriftMode('cosine')}
                >
                  Cosine
                </button>
                <button
                  type="button"
                  className={driftMode === 'rms' ? 'active' : ''}
                  onClick={() => setDriftMode('rms')}
                >
                  RMS Ratio
                </button>
              </div>
            </div>
            <EChartBox option={layerDriftOption} height={270} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="layer_drift"
            title="No Layer-Wise Activation Drift in This Run"
            description="Pick a run with layer_drift or launch layer_drift to compare Anchor vs Target hidden-state geometry."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="layer_drift"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}

        {ortho && orthoOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">DSF++ Gram-Schmidt Orthogonality</h3>
                <div className="card-subtitle">
                  cos(v_exec(L), v_refusal(L)) alignment &amp; orthogonal retained norm
                </div>
              </div>
            </div>
            <EChartBox option={orthoOption} height={270} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="nx_orthogonality"
            title="No Gram-Schmidt Orthogonality Artifact in This Run"
            description="Select a run containing nx_orthogonality to inspect v_exec ⊥ v_refusal separation across layers."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}
      </div>

      <div className="grid-2">
        {router && routerOption ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">MoE Router Drift &amp; Expert Balance</h3>
                <div className="card-subtitle">
                  Router KL, top-K routing flips, load Gini, and starved experts across layers
                </div>
              </div>
              <span className="tag-chip mono">
                Starved experts total:{' '}
                {router.starved_experts.reduce((acc, v) => acc + v, 0)}
              </span>
            </div>
            <EChartBox option={routerOption} height={260} />
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="moe_router_drift"
            title="No MoE Router Drift Artifact in This Run"
            description="Select a run with moe_router_drift to inspect expert routing stability."
            runs={runs}
            onSelectRun={onSelectRun}
          />
        )}

        {ccf ? (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Contrastive Covariance Filtering (CCF) Surgery</h3>
                <div className="card-subtitle">Closed-form anchor null-space projection preview</div>
              </div>
              <span className="badge badge-info mono">λ = {ccf.lambda_reg}</span>
            </div>
            <div className="metric-strip">
              <div className="metric-pill">
                <span className="metric-pill-label">Anchor KL (Before → After)</span>
                <span className="metric-pill-val">
                  {ccf.before_anchor_kl === null && ccf.after_anchor_kl === null
                    ? '—'
                    : `${fmtNum(ccf.before_anchor_kl, 4)} → ${fmtNum(ccf.after_anchor_kl, 4)}`}
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Target ΔNLL (Before → After)</span>
                <span className="metric-pill-val">
                  {ccf.before_target_delta_nll === null && ccf.after_target_delta_nll === null
                    ? '—'
                    : `${fmtSigned(ccf.before_target_delta_nll, 4)} → ${fmtSigned(ccf.after_target_delta_nll, 4)}`}
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Energy Retained</span>
                <span className="metric-pill-val">{fmtPct(ccf.energy_retained, 1)}</span>
              </div>
            </div>
            <div className="kpi-label" style={{ marginBottom: 6 }}>
              Filtered Layers ({ccf.layers_filtered.length})
            </div>
            <div className="pill-list">
              {ccf.layers_filtered.map((layer) => (
                <span key={layer} className="tag-chip mono">
                  L{layer}
                </span>
              ))}
            </div>
          </div>
        ) : (
          <EmptyArtifactState
            artifactKey="ccf_preview"
            title="No CCF Surgery Preview in This Run"
            description="Select a run with ccf_preview or run ccf_surgery from the Experiment Launcher."
            runs={runs}
            onSelectRun={onSelectRun}
            suggestedJobKind="ccf_surgery"
            onLaunchJobKind={onLaunchJobKind}
          />
        )}
      </div>

      {/* Live Target Socket Inspector */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Radio size={15} color="var(--accent-cyan)" />
              Live Target Socket Inspector
            </h3>
            <div className="card-subtitle">
              Probes live Flare observatory capabilities, Vision ON status, and hot-loaded socket states (LoRAs, Steering, Router Bias, Engram, Lexotomy).
            </div>
          </div>
          <div className="toolbar-row">
            <select
              className="select"
              value={effectiveAlias}
              onChange={(e) => setSelectedAlias(e.target.value)}
            >
              {targets.length === 0 && <option value="">No targets configured</option>}
              {targets.map((t) => (
                <option key={t.alias} value={t.alias}>
                  {t.alias} ({t.hardware_class})
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={!effectiveAlias || probing}
              onClick={() => void handleProbe()}
            >
              <RefreshCw size={13} />
              {probing ? 'Probing…' : 'Probe Target'}
            </button>
          </div>
        </div>

        {probeError && <div className="banner-error">{probeError}</div>}

        {probeData && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="metric-strip" style={{ marginBottom: 0 }}>
              <div className="metric-pill">
                <span className="metric-pill-label">Status</span>
                <span className="metric-pill-val">
                  <span className={`badge ${probeData.reachable ? 'badge-pass' : 'badge-fail'}`}>
                    {probeData.reachable ? 'REACHABLE' : 'UNREACHABLE'}
                  </span>
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Latency</span>
                <span className="metric-pill-val">{fmtMs(probeData.latency_ms, 1)}</span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Model / World Size</span>
                <span className="metric-pill-val">
                  {probeData.model_id ?? '—'} (TP{probeData.world_size ?? '?'})
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Geometry</span>
                <span className="metric-pill-val">
                  {probeData.num_layers ?? '?'}L × {probeData.hidden_size ?? '?'}d
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">KV Capacity</span>
                <span className="metric-pill-val">
                  {fmtCompact(probeData.kv_used_tokens, 2)} / {fmtCompact(probeData.kv_max_tokens, 2)}
                </span>
              </div>
              <div className="metric-pill">
                <span className="metric-pill-label">Vision Tower</span>
                <span className="metric-pill-val">
                  <span className={`badge ${probeData.vision_enabled ? 'badge-pass' : 'badge-fail'}`}>
                    {probeData.vision_enabled === null
                      ? 'UNKNOWN'
                      : probeData.vision_enabled
                        ? 'VISION ON'
                        : 'VISION OFF'}
                  </span>
                </span>
              </div>
            </div>

            {probeData.error && <div className="banner-error">{probeData.error}</div>}

            <div>
              <div className="kpi-label" style={{ marginBottom: 6 }}>
                Observatory &amp; Wave 2A Capability Flags
              </div>
              <div className="pill-list">
                {Object.entries(probeData.capabilities ?? {}).map(([cap, enabled]) => (
                  <span key={cap} className={`badge ${enabled ? 'badge-pass' : 'badge-skip'}`}>
                    {enabled ? <CheckCircle2 size={11} /> : <XCircle size={11} />}
                    {cap}
                  </span>
                ))}
              </div>
            </div>

            <div className="grid-3">
              {(['loras', 'steering', 'router_bias', 'engram_overlay', 'lexotomy'] as const).map((sock) => (
                <div key={sock} className="card" style={{ padding: 10 }}>
                  <div className="kpi-label" style={{ marginBottom: 6 }}>
                    Socket: {sock}
                  </div>
                  <pre className="json-box">
                    {JSON.stringify(probeData.sockets?.[sock] ?? {}, null, 2)}
                  </pre>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
