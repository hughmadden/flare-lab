import { GitCompare, Pin } from 'lucide-react';
import type { RunDetail, RunSummary } from '../types/api';
import { OverallGateBadge } from './GateBadge';
import { shortId } from '../utils/format';

export interface RunPickerBarProps {
  runs: RunSummary[];
  selectedRunId: string | null;
  onSelectRun: (runId: string) => void;
  runDetail: RunDetail | null;
  loading?: boolean;
  showOverlayPicker?: boolean;
  overlayRunId?: string | null;
  onSelectOverlay?: (runId: string | null) => void;
  onOpenCompare?: (baselineId: string, candidateId: string) => void;
}

export function RunPickerBar({
  runs,
  selectedRunId,
  onSelectRun,
  runDetail,
  loading,
  showOverlayPicker,
  overlayRunId,
  onSelectOverlay,
  onOpenCompare,
}: RunPickerBarProps) {
  const reasoningLabel = runDetail?.target.reasoning_mode
    ? `${runDetail.target.reasoning_mode}${
        runDetail.target.reasoning_effort ? ` / ${runDetail.target.reasoning_effort}` : ''
      }`
    : null;

  return (
    <div className="run-picker-bar">
      <div className="toolbar-row" style={{ flex: 1 }}>
        <label className="field-label" style={{ minWidth: 260, flex: '1 1 260px', maxWidth: 440 }}>
          <span>Inspected Run</span>
          <select
            className="select"
            value={selectedRunId ?? ''}
            onChange={(e) => {
              if (e.target.value) onSelectRun(e.target.value);
            }}
          >
            {runs.length === 0 && <option value="">No runs recorded</option>}
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.is_baseline ? '★ ' : ''}
                {r.title} [{r.campaign} / {r.suite}]
              </option>
            ))}
          </select>
        </label>

        {showOverlayPicker && onSelectOverlay && (
          <label className="field-label" style={{ minWidth: 220, flex: '0 1 320px' }}>
            <span>Baseline Overlay (optional)</span>
            <select
              className="select"
              value={overlayRunId ?? ''}
              onChange={(e) => onSelectOverlay(e.target.value || null)}
            >
              <option value="">None</option>
              {runs
                .filter((r) => r.run_id !== selectedRunId)
                .map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.is_baseline ? '★ ' : ''}
                    {shortId(r.title, 36)} [{r.campaign}]
                  </option>
                ))}
            </select>
          </label>
        )}

        {showOverlayPicker && overlayRunId && selectedRunId && onOpenCompare && (
          <button
            type="button"
            className="btn btn-sm"
            style={{ alignSelf: 'flex-end' }}
            onClick={() => onOpenCompare(overlayRunId, selectedRunId)}
          >
            <GitCompare size={13} />
            Open Diff Drawer
          </button>
        )}
      </div>

      {loading ? (
        <span className="badge badge-info">Loading run detail…</span>
      ) : runDetail ? (
        <div className="toolbar-row">
          {runDetail.is_baseline && (
            <span className="badge badge-info">
              <Pin size={11} />
              Pinned Baseline
            </span>
          )}
          <span className="tag-chip mono">{runDetail.target.hardware_class}</span>
          <span className="tag-chip mono">{runDetail.target.model_id}</span>
          {reasoningLabel && <span className="tag-chip mono">reasoning: {reasoningLabel}</span>}
          <span className={`badge ${runDetail.target.vision_enabled ? 'badge-pass' : 'badge-fail'}`}>
            Vision {runDetail.target.vision_enabled ? 'ON' : 'OFF'}
          </span>
          <OverallGateBadge
            overallPass={runDetail.gates.overall_pass}
            passedCount={runDetail.gates.passed_count}
            failedCount={runDetail.gates.failed_count}
            warnCount={runDetail.gates.warn_count}
          />
        </div>
      ) : null}
    </div>
  );
}
