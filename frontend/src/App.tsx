import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  LayoutGrid,
  Activity,
  Cpu,
  ShieldCheck,
  GitBranch,
  Gauge,
  PlaySquare,
  Sun,
  Moon,
  RefreshCw,
  GitCompare,
} from 'lucide-react';
import {
  getHealth,
  getOverview,
  getRun,
  getTargets,
  listRuns,
  setBaseline,
} from './api/client';
import type {
  HealthResponse,
  JobKind,
  OverviewResponse,
  RunDetail,
  RunSummary,
  TargetDescriptor,
  ThemeMode,
  ViewId,
} from './types/api';
import { CompareDrawer } from './components/CompareDrawer';
import { OverviewView } from './views/OverviewView';
import { FidelityView } from './views/FidelityView';
import { SurgeryView } from './views/SurgeryView';
import { CanaryView } from './views/CanaryView';
import { CausalView } from './views/CausalView';
import { ServingView } from './views/ServingView';
import { LauncherView } from './views/LauncherView';
import { shortId } from './utils/format';
import { bestViewForRun } from './utils/routing';

const NAV_ITEMS: { id: ViewId; label: string; section: string; icon: typeof LayoutGrid }[] = [
  { id: 'overview', label: 'Overview & Run Matrix', section: 'Ledger', icon: LayoutGrid },
  { id: 'fidelity', label: 'Fidelity, KL & Calibration', section: 'Analysis', icon: Activity },
  { id: 'surgery', label: 'Weight Surgery & Drift', section: 'Analysis', icon: Cpu },
  { id: 'canary', label: 'DSF++ Canaries & TC-01', section: 'Verification', icon: ShieldCheck },
  { id: 'causal', label: 'Causal Attribution Lab', section: 'Analysis', icon: GitBranch },
  { id: 'serving', label: 'Serving & 300k Pareto', section: 'Serving', icon: Gauge },
  { id: 'launcher', label: 'Launcher & Exporter', section: 'Operations', icon: PlaySquare },
];

const VALID_VIEWS = new Set<ViewId>(NAV_ITEMS.map((n) => n.id));

function readHashView(): ViewId {
  const raw = window.location.hash.replace(/^#\/?/, '').split('?')[0] as ViewId;
  return VALID_VIEWS.has(raw) ? raw : 'overview';
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = window.localStorage.getItem('flare-lab-theme');
    return saved === 'light' ? 'light' : 'dark';
  });
  const [activeView, setActiveView] = useState<ViewId>(readHashView);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [targets, setTargets] = useState<TargetDescriptor[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [bootError, setBootError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [runDetail, setRunDetail] = useState<RunDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const [overlayRunId, setOverlayRunId] = useState<string | null>(null);
  const [overlayDetail, setOverlayDetail] = useState<RunDetail | null>(null);

  const [comparePair, setComparePair] = useState<[string | null, string | null]>([null, null]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [pinningRunId, setPinningRunId] = useState<string | null>(null);
  const [launcherJobKind, setLauncherJobKind] = useState<JobKind | undefined>(undefined);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    window.localStorage.setItem('flare-lab-theme', theme);
  }, [theme]);

  useEffect(() => {
    const onHashChange = () => setActiveView(readHashView());
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const navigate = useCallback((view: ViewId) => {
    setActiveView(view);
    if (window.location.hash !== `#${view}`) {
      window.location.hash = `#${view}`;
    }
  }, []);

  const loadLedger = useCallback(async () => {
    setRefreshing(true);
    setBootError(null);
    try {
      const [h, ov, tgs, runList] = await Promise.all([
        getHealth(),
        getOverview(),
        getTargets(),
        listRuns({ limit: 200 }),
      ]);
      setHealth(h);
      setOverview(ov);
      setTargets(tgs);
      setRuns(runList);
      setSelectedRunId((prev) => {
        if (prev && runList.some((r) => r.run_id === prev)) return prev;
        return runList[0]?.run_id ?? null;
      });
    } catch (err: unknown) {
      setBootError(err instanceof Error ? err.message : String(err));
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadLedger();
  }, [loadLedger]);

  useEffect(() => {
    if (!selectedRunId) {
      setRunDetail(null);
      return;
    }
    let active = true;
    setLoadingDetail(true);
    getRun(selectedRunId)
      .then((detail) => {
        if (active) setRunDetail(detail);
      })
      .catch(() => {
        if (active) setRunDetail(null);
      })
      .finally(() => {
        if (active) setLoadingDetail(false);
      });
    return () => {
      active = false;
    };
  }, [selectedRunId]);

  useEffect(() => {
    if (!overlayRunId) {
      setOverlayDetail(null);
      return;
    }
    let active = true;
    getRun(overlayRunId)
      .then((detail) => {
        if (active) setOverlayDetail(detail);
      })
      .catch(() => {
        if (active) setOverlayDetail(null);
      });
    return () => {
      active = false;
    };
  }, [overlayRunId]);

  const handleSelectRun = useCallback(
    (runId: string, jumpView?: ViewId) => {
      setSelectedRunId(runId);
      if (jumpView) navigate(jumpView);
    },
    [navigate],
  );

  const handlePinBaseline = useCallback(
    async (runId: string, isBase: boolean) => {
      setPinningRunId(runId);
      try {
        await setBaseline(runId, isBase);
        await loadLedger();
        if (selectedRunId === runId) {
          const updated = await getRun(runId);
          setRunDetail(updated);
        }
      } catch (err: unknown) {
        setBootError(err instanceof Error ? err.message : String(err));
      } finally {
        setPinningRunId(null);
      }
    },
    [loadLedger, selectedRunId],
  );

  const handleToggleCompareRun = useCallback((runId: string) => {
    setComparePair(([a, b]) => {
      if (a === runId) return [b, null];
      if (b === runId) return [a, null];
      if (!a) return [runId, null];
      if (!b) return [a, runId];
      return [b, runId];
    });
  }, []);

  const handleOpenCompare = useCallback((baselineId: string, candidateId: string) => {
    setComparePair([baselineId, candidateId]);
    setDrawerOpen(true);
  }, []);

  const handleSwapCompare = useCallback(() => {
    setComparePair(([a, b]) => [b, a]);
  }, []);

  const handleInspectOutputRun = useCallback(
    async (runId: string) => {
      const existing = runs.find((r) => r.run_id === runId);
      if (existing) {
        handleSelectRun(runId, bestViewForRun(existing));
        return;
      }
      setSelectedRunId(runId);
      try {
        const detail = await getRun(runId);
        setRunDetail(detail);
        navigate(
          bestViewForRun({
            available_artifacts: detail.available_artifacts ?? Object.keys(detail.artifacts ?? {}),
            suite: detail.suite,
          }),
        );
      } catch {
        navigate('overview');
      }
    },
    [runs, handleSelectRun, navigate],
  );

  const handleLaunchJobKind = useCallback(
    (kind: JobKind) => {
      setLauncherJobKind(kind);
      navigate('launcher');
    },
    [navigate],
  );

  const pinnedSummary = useMemo(() => {
    const pinned = overview?.pinned_baselines;
    if (!pinned) return 'None';
    const entries = Object.entries(pinned);
    if (entries.length === 0) return 'None';
    if (runDetail && pinned[runDetail.campaign]) {
      return `${runDetail.campaign}: ${shortId(pinned[runDetail.campaign], 18)}`;
    }
    return `${entries[0][0]}: ${shortId(entries[0][1], 18)}`;
  }, [overview, runDetail]);

  const activeTargetLabel = useMemo(() => {
    if (runDetail?.target.endpoint_alias && runDetail.target.endpoint_alias !== 'offline') {
      return `${runDetail.target.endpoint_alias} (${runDetail.target.hardware_class})`;
    }
    if (targets[0]) return `${targets[0].alias} (${targets[0].hardware_class})`;
    return 'offline';
  }, [runDetail, targets]);

  const [cmpA, cmpB] = comparePair;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark">FL</div>
          <div>
            <div className="brand-title">FlareLab</div>
            <div className="brand-sub">ML Instrumentation Observatory</div>
          </div>
        </div>

        <nav className="nav-list" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${activeView === item.id ? 'active' : ''}`}
                onClick={() => navigate(item.id)}
              >
                <Icon size={15} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>API Status</span>
            <span className="mono">{health ? `v${health.version}` : 'connecting…'}</span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Active Jobs</span>
            <span className="mono">{health?.active_jobs ?? 0}</span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Local GPU VRAM</span>
            <span className="mono">0 B</span>
          </div>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-meta">
            <span className="status-chip">
              <span className={`status-dot ${health ? '' : 'offline'}`} />
              <span className="status-chip-label">Target</span>
              <span className="mono">{activeTargetLabel}</span>
            </span>

            <span className="status-chip">
              <span className="status-chip-label">Runs</span>
              <span className="mono">{health?.db_runs ?? runs.length}</span>
            </span>

            <span className="status-chip">
              <span className="status-chip-label">Baseline</span>
              <span className="mono">{pinnedSummary}</span>
            </span>

            {(cmpA || cmpB) && (
              <button
                type="button"
                className="btn btn-sm"
                disabled={!cmpA || !cmpB}
                onClick={() => setDrawerOpen(true)}
                title="Open selected pair comparison drawer"
              >
                <GitCompare size={13} />
                <span className="mono">
                  {cmpA ? shortId(cmpA, 12) : '?'} vs {cmpB ? shortId(cmpB, 12) : '?'}
                </span>
              </button>
            )}
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="btn btn-sm"
              disabled={refreshing}
              onClick={() => void loadLedger()}
              title="Reload ledger and targets"
            >
              <RefreshCw size={13} />
              {refreshing ? 'Syncing…' : 'Refresh'}
            </button>

            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? <Sun size={13} /> : <Moon size={13} />}
              {theme === 'dark' ? 'Light' : 'Dark'}
            </button>
          </div>
        </header>

        <main className="page-content">
          {bootError && (
            <div className="banner-error">
              API connection error: {bootError}. Verify FlareLab backend is running and click Refresh.
            </div>
          )}

          {activeView === 'overview' && (
            <OverviewView
              overview={overview}
              runs={runs}
              targets={targets}
              selectedRunId={selectedRunId}
              comparePair={comparePair}
              pinningRunId={pinningRunId}
              onSelectRun={handleSelectRun}
              onPinBaseline={(id, isBase) => void handlePinBaseline(id, isBase)}
              onToggleCompareRun={handleToggleCompareRun}
              onOpenCompare={handleOpenCompare}
              onClearCompare={() => setComparePair([null, null])}
            />
          )}

          {activeView === 'fidelity' && (
            <FidelityView
              runs={runs}
              selectedRunId={selectedRunId}
              runDetail={runDetail}
              loading={loadingDetail}
              overlayRunId={overlayRunId}
              overlayDetail={overlayDetail}
              theme={theme}
              onSelectRun={(id) => handleSelectRun(id)}
              onSelectOverlay={setOverlayRunId}
              onOpenCompare={handleOpenCompare}
              onLaunchJobKind={handleLaunchJobKind}
            />
          )}

          {activeView === 'surgery' && (
            <SurgeryView
              runs={runs}
              targets={targets}
              selectedRunId={selectedRunId}
              runDetail={runDetail}
              loading={loadingDetail}
              theme={theme}
              onSelectRun={(id) => handleSelectRun(id)}
              onLaunchJobKind={handleLaunchJobKind}
            />
          )}

          {activeView === 'canary' && (
            <CanaryView
              runs={runs}
              selectedRunId={selectedRunId}
              runDetail={runDetail}
              loading={loadingDetail}
              theme={theme}
              onSelectRun={(id) => handleSelectRun(id)}
              onLaunchJobKind={handleLaunchJobKind}
            />
          )}

          {activeView === 'causal' && (
            <CausalView
              runs={runs}
              selectedRunId={selectedRunId}
              runDetail={runDetail}
              loading={loadingDetail}
              theme={theme}
              onSelectRun={(id) => handleSelectRun(id)}
              onLaunchJobKind={handleLaunchJobKind}
            />
          )}

          {activeView === 'serving' && (
            <ServingView
              overview={overview}
              runs={runs}
              selectedRunId={selectedRunId}
              runDetail={runDetail}
              loading={loadingDetail}
              theme={theme}
              onSelectRun={(id) => handleSelectRun(id)}
              onLaunchJobKind={handleLaunchJobKind}
            />
          )}

          {activeView === 'launcher' && (
            <LauncherView
              targets={targets}
              runs={runs}
              initialJobKind={launcherJobKind}
              onRefreshLedger={() => void loadLedger()}
              onInspectRun={(id) => void handleInspectOutputRun(id)}
            />
          )}
        </main>
      </div>

      {drawerOpen && cmpA && cmpB && (
        <CompareDrawer
          baselineId={cmpA}
          candidateId={cmpB}
          theme={theme}
          onClose={() => setDrawerOpen(false)}
          onSwap={handleSwapCompare}
        />
      )}
    </div>
  );
}
export default App;
