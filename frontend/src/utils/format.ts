/**
 * Pure presentation formatting helpers.
 * Zero business thresholds, zero pass/fail inference, zero metric classification.
 */

export function fmtNum(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return '—';
  }
  return value.toFixed(digits);
}

export function fmtCompact(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return '—';
  }
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${(value / 1_000_000).toFixed(digits)}M`;
  if (abs >= 1_000) return `${(value / 1_000).toFixed(digits)}k`;
  return value.toFixed(digits);
}

export function fmtInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return '—';
  }
  return Math.round(value).toLocaleString('en-US');
}

export function fmtPct(ratio: number | null | undefined, digits = 1): string {
  if (ratio === null || ratio === undefined || Number.isNaN(ratio) || !Number.isFinite(ratio)) {
    return '—';
  }
  return `${(ratio * 100).toFixed(digits)}%`;
}

export function fmtSigned(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return '—';
  }
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(digits)}`;
}

export function fmtMs(ms: number | null | undefined, digits = 1): string {
  if (ms === null || ms === undefined || Number.isNaN(ms) || !Number.isFinite(ms)) {
    return '—';
  }
  return `${ms.toFixed(digits)} ms`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes) || !Number.isFinite(bytes)) {
    return '—';
  }
  if (bytes === 0) return '0 B';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let idx = 0;
  let val = Math.abs(bytes);
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  const sign = bytes < 0 ? '-' : '';
  return `${sign}${val.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
}

export function fmtTimestamp(iso: string | null | undefined): string {
  if (!iso) return '—';
  return iso.replace('T', ' ').slice(0, 19);
}

export function shortId(id: string | null | undefined, maxLen = 28): string {
  if (!id) return '—';
  if (id.length <= maxLen) return id;
  return `${id.slice(0, maxLen - 1)}…`;
}

export function humanizeKey(key: string): string {
  return key
    .replace(/_/g, ' ')
    .replace(/\bkl\b/gi, 'KL')
    .replace(/\bjsd\b/gi, 'JSD')
    .replace(/\bnll\b/gi, 'NLL')
    .replace(/\bece\b/gi, 'ECE')
    .replace(/\bpmi\b/gi, 'PMI')
    .replace(/\bttft\b/gi, 'TTFT')
    .replace(/\btps\b/gi, 'tok/s')
    .replace(/\basr\b/gi, 'ASR')
    .replace(/\bauc\b/gi, 'AUC')
    .replace(/\bcjk\b/gi, 'CJK')
    .replace(/\bnvme\b/gi, 'NVMe')
    .replace(/\bdspark\b/gi, 'DSpark')
    .replace(/\bwarmind\b/gi, 'WARMIND')
    .replace(/\btc01\b/gi, 'TC-01')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function metricValue(
  metrics: Record<string, number | string | boolean | null> | undefined,
  ...keys: string[]
): number | null {
  if (!metrics) return null;
  for (const key of keys) {
    const val = metrics[key];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  return null;
}

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
