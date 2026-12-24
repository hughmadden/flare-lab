import { CheckCircle2, XCircle, AlertTriangle, MinusCircle, ArrowUpRight, ArrowDownRight, Minus } from 'lucide-react';
import type { DeltaDirection, GateStatus, JobStatus } from '../types/api';

export function GateStatusBadge({ status, label }: { status: GateStatus; label?: string }) {
  const text = label ?? status.toUpperCase();
  if (status === 'pass') {
    return (
      <span className="badge badge-pass">
        <CheckCircle2 size={12} />
        {text}
      </span>
    );
  }
  if (status === 'fail') {
    return (
      <span className="badge badge-fail">
        <XCircle size={12} />
        {text}
      </span>
    );
  }
  if (status === 'warn') {
    return (
      <span className="badge badge-warn">
        <AlertTriangle size={12} />
        {text}
      </span>
    );
  }
  return (
    <span className="badge badge-skip">
      <MinusCircle size={12} />
      {text}
    </span>
  );
}

export function OverallGateBadge({
  overallPass,
  passedCount,
  failedCount,
  warnCount,
}: {
  overallPass: boolean;
  passedCount: number;
  failedCount: number;
  warnCount: number;
}) {
  const total = passedCount + failedCount + warnCount;
  const label = overallPass
    ? `PASS ${passedCount}/${total}${warnCount > 0 ? ` (${warnCount}w)` : ''}`
    : `FAIL ${failedCount} of ${total}`;
  return <GateStatusBadge status={overallPass ? 'pass' : 'fail'} label={label} />;
}

export function DirectionBadge({ direction }: { direction: DeltaDirection }) {
  if (direction === 'improved') {
    return (
      <span className="badge badge-pass">
        <ArrowUpRight size={12} />
        Improved
      </span>
    );
  }
  if (direction === 'regressed') {
    return (
      <span className="badge badge-fail">
        <ArrowDownRight size={12} />
        Regressed
      </span>
    );
  }
  return (
    <span className="badge badge-skip">
      <Minus size={12} />
      Neutral
    </span>
  );
}

export function JobStatusBadge({ status }: { status: JobStatus }) {
  const map: Record<JobStatus, { cls: string; text: string }> = {
    queued: { cls: 'badge-skip', text: 'QUEUED' },
    running: { cls: 'badge-info', text: 'RUNNING' },
    completed: { cls: 'badge-pass', text: 'COMPLETED' },
    succeeded: { cls: 'badge-pass', text: 'SUCCEEDED' },
    failed: { cls: 'badge-fail', text: 'FAILED' },
  };
  const cfg = map[status] ?? { cls: 'badge-skip', text: status.toUpperCase() };
  return <span className={`badge ${cfg.cls}`}>{cfg.text}</span>;
}
