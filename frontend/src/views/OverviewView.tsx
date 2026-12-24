import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, GitCompare, Pin, PinOff, Search, Eye, X } from 'lucide-react';
import type { OverviewResponse, RunSummary, TargetDescriptor, ViewId } from '../types/api';
import { GateStatusBadge, OverallGateBadge } from '../components/GateBadge';
import { fmtNum, fmtPct, fmtTimestamp, metricValue, shortId } from '../utils/format';

export interface OverviewViewProps {
  overview: OverviewResponse | null;
  runs: RunSummary[];
  targets: TargetDescriptor[];
  selectedRunId: string | null;
  comparePair: [string | null, string | null];
  pinningRunId: string | null;
  onSelectRun: (runId: string, jumpView?: ViewId) => void;
  onPinBaseline: (runId: string, isBaseline: boolean) => void;
  onToggleCompareRun: (runId: string) => void;
  onOpenCompare: (baselineId: string, candidateId: string) => void;
  onClearCompare: () => void;
}

type SortField = 'created_at' | 'title' | 'campaign' | 'anchor_kl' | 'dspark_tau' | 'decode_c1_code' | 'pass';

function bestViewForRun(run: RunSummary): ViewId {
  const arts = new Set(run.available_artifacts ?? []);
  if (arts.has('concurrency_matrix') || arts.has('dspark_depth') || arts.has('release_offload')) return 'serving';
  if (arts.has('kl_domains') || arts.has('kl_ecdf') || arts.has('calibration_ece')) return 'fidelity';
  if (arts.has('lora_svd') || arts.has('layer_drift') || arts.has('moe_router_drift')) return 'surgery';
  if (arts.has('canary_pyramid') || arts.has('tc01_matrix') || arts.has('sniper_bank')) return 'canary';
  if (arts.has('causal_swap') || arts.has('dla_waterfall') || arts.has('knockout')) return 'causal';
  return 'fidelity';
}

export function OverviewView({
  overview,
  runs,
  targets,
  selectedRunId,
  comparePair,
  pinningRunId,
  onSelectRun,
  onPinBaseline,
  onToggleCompareRun,
  onOpenCompare,
  onClearCompare,
}: OverviewViewProps) {
  const [campaignFilter, setCampaignFilter] = useState('');
  const [suiteFilter, setSuiteFilter] = useState('');
  const [hardwareFilter, setHardwareFilter] = useState('');
  const [tagFilter, setTagFilter] = useState('');
  const [searchText, setSearchText] = useState('');
  const [sortField, setSortField] = useState<SortField>('created_at');
  const [sortAsc, setSortAsc] = useState(false);
  const [expandedGatesId, setExpandedGatesId] = useState<string | null>(null);

  const filterOptions = useMemo(() => {
    const campaigns = Array.from(new Set(runs.map((r) => r.campaign))).sort();
    const suites = Array.from(new Set(runs.map((r) => r.suite))).sort();
    const hardwares = Array.from(new Set(runs.map((r) => r.target.hardware_class))).sort();
    const tags = Array.from(new Set(runs.flatMap((r) => r.tags))).sort();
    return { campaigns, suites, hardwares, tags };
  }, [runs]);

  const bestVerifiedCandidate = useMemo(() => {
    const passing = runs.filter((r) => r.gates.overall_pass && !r.is_baseline);
    if (passing.length > 0) return passing[0];
    return runs.find((r) => r.gates.overall_pass) ?? null;
  }, [runs]);

  const filteredRuns = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    const out = runs.filter((r) => {
      if (campaignFilter && r.campaign !== campaignFilter) return false;
      if (suiteFilter && r.suite !== suiteFilter) return false;
      if (hardwareFilter && r.target.hardware_class !== hardwareFilter) return false;
      if (tagFilter && !r.tags.includes(tagFilter)) return false;
      if (q) {
        const hay = [
          r.run_id,
          r.title,
          r.campaign,
          r.suite,
          r.target.model_id,
          r.target.hardware_class,
          r.intervention.adapter_name ?? '',
          ...r.tags,
        ]
          .join(' ')
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    out.sort((a, b) => {
      let cmp = 0;
      switch (sortField) {
        case 'created_at':
          cmp = a.created_at.localeCompare(b.created_at);
          break;
        case 'title':
          cmp = a.title.localeCompare(b.title);
          break;
        case 'campaign':
          cmp = a.campaign.localeCompare(b.campaign);
          break;
        case 'anchor_kl': {
          const av = metricValue(a.summary_metrics, 'anchor_kl_fwd_mean', 'first_token_mean_kl') ?? Number.POSITIVE_INFINITY;
          const bv = metricValue(b.summary_metrics, 'anchor_kl_fwd_mean', 'first_token_mean_kl') ?? Number.POSITIVE_INFINITY;
          cmp = av - bv;
          break;
        }
        case 'dspark_tau': {
          const av = metricValue(a.summary_metrics, 'dspark_tau_code') ?? -1;
          const bv = metricValue(b.summary_metrics, 'dspark_tau_code') ?? -1;
          cmp = av - bv;
          break;
        }
        case 'decode_c1_code': {
          const av = metricValue(a.summary_metrics, 'decode_c1_code') ?? -1;
          const bv = metricValue(b.summary_metrics, 'decode_c1_code') ?? -1;
          cmp = av - bv;
          break;
        }
        case 'pass':
          cmp = Number(a.gates.overall_pass) - Number(b.gates.overall_pass);
          break;
      }
      return sortAsc ? cmp : -cmp;
    });
    return out;
  }, [runs, campaignFilter, suiteFilter, hardwareFilter, tagFilter, searchText, sortField, sortAsc]);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc((prev) => !prev);
    } else {
      setSortField(field);
      setSortAsc(field === 'title' || field === 'campaign' || field === 'anchor_kl');
    }
  };

  const renderSortIcon = (field: SortField) => {
    if (sortField !== field) return <ArrowUpDown size={11} style={{ opacity: 0.45, marginLeft: 3 }} />;
    return sortAsc ? <ArrowUp size={11} style={{ marginLeft: 3 }} /> : <ArrowDown size={11} style={{ marginLeft: 3 }} />;
  };

  const hasFilters = Boolean(campaignFilter || suiteFilter || hardwareFilter || tagFilter || searchText);

  const [cmpA, cmpB] = comparePair;
  const runById = useMemo(() => new Map(runs.map((r) => [r.run_id, r])), [runs]);

  return (
    <>
      <div className="grid-4">
        <div className="kpi-card">
          <span className="kpi-label">Total Ledger Runs</span>
          <span className="kpi-value">{overview ? overview.total_runs : runs.length}</span>
          <span className="kpi-sub">
            {(overview?.campaigns.length ?? filterOptions.campaigns.length)} active campaigns
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Hard Gate Pass Rate</span>
          <span className="kpi-value">
            {overview ? fmtPct(overview.pass_rate, 1) : '—'}
          </span>
          <span className="kpi-sub">
            {runs.filter((r) => r.gates.overall_pass).length} passing / {runs.length} shown
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Configured Targets</span>
          <span className="kpi-value">{targets.length}</span>
          <span className="kpi-sub">
            {targets.length > 0 ? targets.map((t) => t.alias).join(', ') : 'No targets configured'}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Latest Verified Candidate</span>
          <span className="kpi-value" style={{ fontSize: 15, lineHeight: 1.35 }}>
            {bestVerifiedCandidate ? shortId(bestVerifiedCandidate.title, 30) : '—'}
          </span>
          <span className="kpi-sub">
            {bestVerifiedCandidate
              ? `${bestVerifiedCandidate.campaign} • ${bestVerifiedCandidate.target.hardware_class}`
              : 'No passing candidate run yet'}
          </span>
        </div>
      </div>

      {(cmpA || cmpB) && (
        <div className="card" style={{ padding: '10px 14px', borderColor: 'var(--accent-cyan)' }}>
          <div className="toolbar-row" style={{ justifyContent: 'space-between' }}>
            <div className="toolbar-row">
              <GitCompare size={15} color="var(--accent-cyan)" />
              <span style={{ fontWeight: 600 }}>Comparison Pair:</span>
              <span className="tag-chip mono">
                A: {cmpA ? shortId(runById.get(cmpA)?.title ?? cmpA, 28) : 'pick baseline'}
              </span>
              <span>vs</span>
              <span className="tag-chip mono">
                B: {cmpB ? shortId(runById.get(cmpB)?.title ?? cmpB, 28) : 'pick candidate'}
              </span>
            </div>
            <div className="toolbar-row">
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={!cmpA || !cmpB}
                onClick={() => {
                  if (cmpA && cmpB) onOpenCompare(cmpA, cmpB);
                }}
              >
                <GitCompare size={13} />
                Open Side-by-Side Diff
              </button>
              <button type="button" className="btn btn-sm btn-ghost" onClick={onClearCompare}>
                <X size={13} />
                Clear
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Run Matrix &amp; Reproducible Ledger</h2>
            <div className="card-subtitle">
              Filter by campaign, suite, hardware, or tag. Pin campaign baselines or select two runs for paired diffing.
            </div>
          </div>
          <span className="tag-chip mono">
            Showing {filteredRuns.length} / {runs.length}
          </span>
        </div>

        <div className="toolbar-row" style={{ marginBottom: 12 }}>
          <div style={{ position: 'relative', flex: '1 1 220px', maxWidth: 320 }}>
            <Search
              size={13}
              style={{
                position: 'absolute',
                left: 9,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-muted)',
              }}
            />
            <input
              type="text"
              className="input"
              style={{ width: '100%', paddingLeft: 28 }}
              placeholder="Search title, run_id, adapter, model…"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
            />
          </div>

          <select
            className="select"
            aria-label="Filter by campaign"
            value={campaignFilter}
            onChange={(e) => setCampaignFilter(e.target.value)}
          >
            <option value="">All Campaigns</option>
            {filterOptions.campaigns.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <select
            className="select"
            aria-label="Filter by suite"
            value={suiteFilter}
            onChange={(e) => setSuiteFilter(e.target.value)}
          >
            <option value="">All Suites</option>
            {filterOptions.suites.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <select
            className="select"
            aria-label="Filter by hardware"
            value={hardwareFilter}
            onChange={(e) => setHardwareFilter(e.target.value)}
          >
            <option value="">All Hardware</option>
            {filterOptions.hardwares.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>

          <select
            className="select"
            aria-label="Filter by tag"
            value={tagFilter}
            onChange={(e) => setTagFilter(e.target.value)}
          >
            <option value="">All Tags</option>
            {filterOptions.tags.map((t) => (
              <option key={t} value={t}>
                #{t}
              </option>
            ))}
          </select>

          {hasFilters && (
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => {
                setCampaignFilter('');
                setSuiteFilter('');
                setHardwareFilter('');
                setTagFilter('');
                setSearchText('');
              }}
            >
              Reset
            </button>
          )}
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th style={{ width: 34 }} title="Select for comparison">
                  Cmp
                </th>
                <th className="sortable" onClick={() => toggleSort('title')}>
                  Run / Title {renderSortIcon('title')}
                </th>
                <th className="sortable" onClick={() => toggleSort('campaign')}>
                  Campaign &amp; Suite {renderSortIcon('campaign')}
                </th>
                <th>Hardware &amp; Intervention</th>
                <th className="num sortable" onClick={() => toggleSort('anchor_kl')}>
                  Anchor KL {renderSortIcon('anchor_kl')}
                </th>
                <th className="num sortable" onClick={() => toggleSort('dspark_tau')}>
                  DSpark τ {renderSortIcon('dspark_tau')}
                </th>
                <th className="num sortable" onClick={() => toggleSort('decode_c1_code')}>
                  C=1 Code {renderSortIcon('decode_c1_code')}
                </th>
                <th className="sortable" onClick={() => toggleSort('pass')}>
                  Hard Gates {renderSortIcon('pass')}
                </th>
                <th className="sortable" onClick={() => toggleSort('created_at')}>
                  Created {renderSortIcon('created_at')}
                </th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredRuns.length === 0 ? (
                <tr>
                  <td colSpan={10} style={{ textAlign: 'center', padding: 28, color: 'var(--text-muted)' }}>
                    No runs match the current filters.
                  </td>
                </tr>
              ) : (
                filteredRuns.map((run) => {
                  const kl = metricValue(run.summary_metrics, 'anchor_kl_fwd_mean', 'first_token_mean_kl');
                  const tau = metricValue(run.summary_metrics, 'dspark_tau_code');
                  const c1Code = metricValue(run.summary_metrics, 'decode_c1_code');
                  const isCompared = cmpA === run.run_id || cmpB === run.run_id;
                  const pinnedForCampaign = overview?.pinned_baselines?.[run.campaign];
                  const isExpanded = expandedGatesId === run.run_id;

                  return (
                    <tr
                      key={run.run_id}
                      className={selectedRunId === run.run_id ? 'selected-row' : undefined}
                    >
                      <td>
                        <input
                          type="checkbox"
                          checked={isCompared}
                          onChange={() => onToggleCompareRun(run.run_id)}
                          aria-label={`Select ${run.title} for comparison`}
                        />
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          {run.is_baseline && (
                            <span className="badge badge-info" title="Pinned campaign baseline">
                              BASE
                            </span>
                          )}
                          <button
                            type="button"
                            className="btn-ghost"
                            style={{
                              padding: 0,
                              border: 'none',
                              background: 'transparent',
                              color: 'var(--text-primary)',
                              fontWeight: 600,
                              textAlign: 'left',
                              cursor: 'pointer',
                            }}
                            onClick={() => onSelectRun(run.run_id, bestViewForRun(run))}
                          >
                            {run.title}
                          </button>
                        </div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                          {run.run_id}
                        </div>
                        {run.tags.length > 0 && (
                          <div className="pill-list" style={{ marginTop: 4 }}>
                            {run.tags.slice(0, 5).map((tag) => (
                              <span key={tag} className="tag-chip">
                                #{tag}
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td>
                        <div style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{run.campaign}</div>
                        <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                          {run.suite}
                        </div>
                      </td>
                      <td>
                        <div className="mono" style={{ fontSize: 12 }}>
                          {run.target.hardware_class}
                        </div>
                        <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                          {run.intervention.kind}
                          {run.intervention.adapter_name ? ` • ${run.intervention.adapter_name}` : ''}
                          {typeof run.intervention.lora_scale === 'number'
                            ? ` (s=${run.intervention.lora_scale})`
                            : ''}
                        </div>
                      </td>
                      <td className="num">{kl !== null ? fmtNum(kl, 4) : '—'}</td>
                      <td className="num">{tau !== null ? fmtNum(tau, 2) : '—'}</td>
                      <td className="num">{c1Code !== null ? `${c1Code.toFixed(1)}` : '—'}</td>
                      <td>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 4, alignItems: 'flex-start' }}>
                          <button
                            type="button"
                            style={{ background: 'none', border: 'none', padding: 0, cursor: 'pointer' }}
                            onClick={() => setExpandedGatesId(isExpanded ? null : run.run_id)}
                            title="Click to inspect individual gate checks"
                          >
                            <OverallGateBadge
                              overallPass={run.gates.overall_pass}
                              passedCount={run.gates.passed_count}
                              failedCount={run.gates.failed_count}
                              warnCount={run.gates.warn_count}
                            />
                          </button>
                          {isExpanded && (
                            <div className="pill-list" style={{ marginTop: 4, maxWidth: 280 }}>
                              {run.gates.checks.map((chk) => (
                                <GateStatusBadge
                                  key={chk.name}
                                  status={chk.status}
                                  label={`${chk.name}: ${String(chk.measured ?? '—')}`}
                                />
                              ))}
                            </div>
                          )}
                        </div>
                      </td>
                      <td className="mono" style={{ fontSize: 11.5, whiteSpace: 'nowrap' }}>
                        {fmtTimestamp(run.created_at)}
                      </td>
                      <td>
                        <div className="toolbar-row" style={{ gap: 4, flexWrap: 'nowrap' }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            title="Inspect run artifacts"
                            onClick={() => onSelectRun(run.run_id, bestViewForRun(run))}
                          >
                            <Eye size={12} />
                            Inspect
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={pinningRunId === run.run_id}
                            title={run.is_baseline ? 'Unpin baseline' : 'Pin as campaign baseline'}
                            onClick={() => onPinBaseline(run.run_id, !run.is_baseline)}
                          >
                            {run.is_baseline ? <PinOff size={12} /> : <Pin size={12} />}
                          </button>
                          {pinnedForCampaign && pinnedForCampaign !== run.run_id && (
                            <button
                              type="button"
                              className="btn btn-sm"
                              title="Diff against pinned campaign baseline"
                              onClick={() => onOpenCompare(pinnedForCampaign, run.run_id)}
                            >
                              <GitCompare size={12} />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
