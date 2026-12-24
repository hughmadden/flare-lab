/**
 * Single owning module for all FlareLab REST & WebSocket API transport.
 *
 * CRITICAL SUBPATH INVARIANT:
 * Every HTTP and WebSocket URL is constructed via `new URL('api/v1/...', document.baseURI)`.
 * Zero hardcoded root paths (`/api/...`), guaranteeing identical operation at root
 * and behind any reverse-proxy subpath prefix.
 */

import type {
  CompareResponse,
  HealthResponse,
  JobLogLine,
  JobRecord,
  LaunchJobRequest,
  OverviewResponse,
  ReportExportRequest,
  ReportExportResponse,
  RunDetail,
  RunSummary,
  TargetDescriptor,
  TargetProbeResponse,
} from '../types/api';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(`HTTP ${status}: ${detail}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function resolveAppBaseUrl(): string {
  const base = new URL(document.baseURI);
  if (!base.pathname.endsWith('/') && !base.pathname.toLowerCase().endsWith('.html')) {
    base.pathname = `${base.pathname}/`;
  }
  return base.toString();
}

export function buildApiUrl(relativePath: string, query?: Record<string, string | number | undefined>): string {
  const normalized = relativePath.replace(/^\/+/, '');
  const url = new URL(normalized, resolveAppBaseUrl());
  if (query) {
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== '') {
        url.searchParams.set(k, String(v));
      }
    }
  }
  return url.toString();
}

export function buildWsUrl(relativePath: string): string {
  const normalized = relativePath.replace(/^\/+/, '');
  const url = new URL(normalized, resolveAppBaseUrl());
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url.toString();
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = res.statusText || 'Request failed';
    try {
      const parsed = (await res.json()) as { detail?: unknown; error?: unknown };
      if (typeof parsed.detail === 'string') {
        detail = parsed.detail;
      } else if (parsed.detail !== undefined) {
        detail = JSON.stringify(parsed.detail);
      } else if (typeof parsed.error === 'string') {
        detail = parsed.error;
      }
    } catch {
      const txt = await res.text().catch(() => '');
      if (txt) detail = txt.slice(0, 300);
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>(buildApiUrl('api/v1/health'));
}

export async function getTargets(): Promise<TargetDescriptor[]> {
  const data = await requestJson<{ targets: TargetDescriptor[] }>(buildApiUrl('api/v1/targets'));
  return data.targets ?? [];
}

export function probeTarget(alias: string): Promise<TargetProbeResponse> {
  return requestJson<TargetProbeResponse>(
    buildApiUrl(`api/v1/targets/${encodeURIComponent(alias)}/probe`),
    { method: 'POST' },
  );
}

export function getOverview(): Promise<OverviewResponse> {
  return requestJson<OverviewResponse>(buildApiUrl('api/v1/dashboard/overview'));
}

export interface ListRunsParams {
  campaign?: string;
  suite?: string;
  hardware?: string;
  tag?: string;
  limit?: number;
}

export async function listRuns(params?: ListRunsParams): Promise<RunSummary[]> {
  const data = await requestJson<{ runs: RunSummary[] }>(
    buildApiUrl('api/v1/runs', {
      campaign: params?.campaign,
      suite: params?.suite,
      hardware: params?.hardware,
      tag: params?.tag,
      limit: params?.limit,
    }),
  );
  return data.runs ?? [];
}

export function getRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(buildApiUrl(`api/v1/runs/${encodeURIComponent(runId)}`));
}

export function setBaseline(runId: string, isBaseline: boolean): Promise<RunDetail> {
  return requestJson<RunDetail>(
    buildApiUrl(`api/v1/runs/${encodeURIComponent(runId)}/baseline`),
    {
      method: 'POST',
      body: JSON.stringify({ is_baseline: isBaseline }),
    },
  );
}

export function compareRuns(baselineId: string, candidateId: string): Promise<CompareResponse> {
  return requestJson<CompareResponse>(
    buildApiUrl('api/v1/compare', { baseline: baselineId, candidate: candidateId }),
  );
}

export async function listJobs(limit = 50): Promise<JobRecord[]> {
  const data = await requestJson<{ jobs?: JobRecord[] } | JobRecord[]>(
    buildApiUrl('api/v1/jobs', { limit }),
  );
  if (Array.isArray(data)) return data;
  return data.jobs ?? [];
}

export function getJob(jobId: string): Promise<JobRecord> {
  return requestJson<JobRecord>(buildApiUrl(`api/v1/jobs/${encodeURIComponent(jobId)}`));
}

export function launchJob(req: LaunchJobRequest): Promise<JobRecord> {
  return requestJson<JobRecord>(buildApiUrl('api/v1/jobs'), {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export interface JobStreamHandlers {
  onLog: (line: JobLogLine) => void;
  onStatus?: (status: 'connected' | 'polling' | 'closed') => void;
  onComplete?: (runId: string | null) => void;
}

/**
 * Connects to `WS api/v1/jobs/{job_id}/stream` and falls back to HTTP polling
 * if the WebSocket fails or closes before the job terminates.
 */
export function subscribeJobStream(jobId: string, handlers: JobStreamHandlers): () => void {
  let disposed = false;
  let terminal = false;
  let completedNotified = false;
  let ws: WebSocket | null = null;
  let pollTimer: number | null = null;
  let seenCount = 0;

  const isTerminalStatus = (status: string | undefined): boolean =>
    status === 'completed' || status === 'succeeded' || status === 'failed';

  const notifyComplete = (runId: string | null) => {
    if (completedNotified) return;
    completedNotified = true;
    handlers.onComplete?.(runId);
  };

  const stopPolling = () => {
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  };

  const startPolling = () => {
    if (disposed || terminal || pollTimer !== null) return;
    handlers.onStatus?.('polling');
    const tick = async () => {
      if (disposed || terminal) return;
      try {
        const job = await getJob(jobId);
        if (disposed || terminal) return;
        const logs = job.logs ?? [];
        for (let i = seenCount; i < logs.length; i += 1) {
          handlers.onLog(logs[i]);
        }
        seenCount = Math.max(seenCount, logs.length);
        if (isTerminalStatus(job.status)) {
          terminal = true;
          stopPolling();
          handlers.onStatus?.('closed');
          notifyComplete(job.run_id ?? null);
        }
      } catch {
        // Keep polling on transient error until cancelled
      }
    };
    void tick();
    pollTimer = window.setInterval(() => {
      void tick();
    }, 2000);
  };

  try {
    ws = new WebSocket(buildWsUrl(`api/v1/jobs/${encodeURIComponent(jobId)}/stream`));
    ws.onopen = () => {
      if (!disposed && !terminal) handlers.onStatus?.('connected');
    };
    ws.onmessage = (ev) => {
      if (disposed || terminal) return;
      try {
        const payload = JSON.parse(String(ev.data)) as JobLogLine & { status?: string };
        if (payload.level === 'keepalive') return;
        seenCount += 1;
        handlers.onLog(payload);
        if (isTerminalStatus(payload.status)) {
          terminal = true;
          stopPolling();
          handlers.onStatus?.('closed');
          notifyComplete(payload.run_id ?? null);
          if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
            ws.close();
          }
        }
      } catch {
        // Ignore non-JSON keepalive frames
      }
    };
    ws.onerror = () => {
      if (disposed || terminal) return;
      ws?.close();
      startPolling();
    };
    ws.onclose = () => {
      if (disposed || terminal) return;
      startPolling();
    };
  } catch {
    startPolling();
  }

  return () => {
    disposed = true;
    stopPolling();
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
  };
}

export function exportReport(req: ReportExportRequest): Promise<ReportExportResponse> {
  return requestJson<ReportExportResponse>(buildApiUrl('api/v1/reports/export'), {
    method: 'POST',
    body: JSON.stringify(req),
  });
}
