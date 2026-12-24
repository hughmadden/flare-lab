import { Play, Layers } from 'lucide-react';
import type { ArtifactKey, JobKind, RunSummary } from '../types/api';
import { shortId } from '../utils/format';

export interface EmptyArtifactStateProps {
  artifactKey: ArtifactKey;
  title: string;
  description: string;
  runs: RunSummary[];
  onSelectRun: (runId: string) => void;
  suggestedJobKind?: JobKind;
  onLaunchJobKind?: (kind: JobKind) => void;
}

export function EmptyArtifactState({
  artifactKey,
  title,
  description,
  runs,
  onSelectRun,
  suggestedJobKind,
  onLaunchJobKind,
}: EmptyArtifactStateProps) {
  const matchingRuns = runs.filter(
    (r) => Array.isArray(r.available_artifacts) && r.available_artifacts.includes(artifactKey),
  );

  return (
    <div className="empty-card">
      <div className="empty-title">{title}</div>
      <div className="empty-desc">{description}</div>

      {matchingRuns.length > 0 && (
        <div>
          <div className="kpi-label" style={{ marginBottom: 6 }}>
            <Layers size={11} style={{ marginRight: 4, verticalAlign: 'middle' }} />
            Runs containing <code className="mono">{artifactKey}</code> ({matchingRuns.length})
          </div>
          <div className="pill-list">
            {matchingRuns.slice(0, 8).map((run) => (
              <button
                key={run.run_id}
                type="button"
                className="btn btn-sm"
                onClick={() => onSelectRun(run.run_id)}
                title={`${run.title} (${run.run_id})`}
              >
                <span>{shortId(run.title, 34)}</span>
                <span className="tag-chip mono">{run.campaign}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {suggestedJobKind && onLaunchJobKind && (
        <button
          type="button"
          className="btn btn-sm btn-primary"
          onClick={() => onLaunchJobKind(suggestedJobKind)}
        >
          <Play size={12} />
          Launch {suggestedJobKind} in Experiment Launcher
        </button>
      )}
    </div>
  );
}
