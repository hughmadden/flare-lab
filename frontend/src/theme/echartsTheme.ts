/**
 * Scientific colorblind-safe palette & shared Apache ECharts builders
 * supporting Dark Slate and Light themes cleanly.
 */

import type { EChartsOption } from 'echarts';
import type { ThemeMode } from '../types/api';

export const PALETTE = {
  cyan: '#22d3ee',
  emerald: '#10b981',
  amber: '#f59e0b',
  rose: '#f43f5e',
  violet: '#a78bfa',
  slate: '#94a3b8',
  sky: '#38bdf8',
  teal: '#14b8a6',
} as const;

export const SERIES_COLORS = [
  PALETTE.cyan,
  PALETTE.emerald,
  PALETTE.amber,
  PALETTE.violet,
  PALETTE.rose,
  PALETTE.slate,
];

export interface ChartTokens {
  text: string;
  muted: string;
  gridLine: string;
  axisLine: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipText: string;
  surface: string;
  heatmapSequential: string[];
  heatmapDiverging: string[];
}

export function getChartTokens(theme: ThemeMode): ChartTokens {
  if (theme === 'light') {
    return {
      text: '#0f172a',
      muted: '#475569',
      gridLine: 'rgba(15, 23, 42, 0.08)',
      axisLine: 'rgba(15, 23, 42, 0.22)',
      tooltipBg: '#ffffff',
      tooltipBorder: '#cbd5e1',
      tooltipText: '#0f172a',
      surface: '#ffffff',
      heatmapSequential: ['#f1f5f9', '#bae6fd', '#38bdf8', '#0284c7', '#f59e0b', '#e11d48'],
      heatmapDiverging: ['#0284c7', '#38bdf8', '#f1f5f9', '#fbbf24', '#e11d48'],
    };
  }
  return {
    text: '#e2e8f0',
    muted: '#94a3b8',
    gridLine: 'rgba(148, 163, 184, 0.12)',
    axisLine: 'rgba(148, 163, 184, 0.28)',
    tooltipBg: '#0f172a',
    tooltipBorder: '#334155',
    tooltipText: '#f1f5f9',
    surface: '#0b1220',
    heatmapSequential: ['#0f172a', '#164e63', '#0891b2', '#22d3ee', '#f59e0b', '#f43f5e'],
    heatmapDiverging: ['#22d3ee', '#0e7490', '#1e293b', '#f59e0b', '#f43f5e'],
  };
}

export function baseChartOption(theme: ThemeMode): EChartsOption {
  const t = getChartTokens(theme);
  return {
    backgroundColor: 'transparent',
    color: SERIES_COLORS,
    animationDuration: 260,
    textStyle: {
      fontFamily: "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif",
      color: t.text,
      fontSize: 12,
    },
    tooltip: {
      backgroundColor: t.tooltipBg,
      borderColor: t.tooltipBorder,
      borderWidth: 1,
      textStyle: {
        color: t.tooltipText,
        fontSize: 12,
        fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace",
      },
      extraCssText: 'box-shadow: 0 8px 24px rgba(0,0,0,0.35); border-radius: 6px;',
    },
    legend: {
      top: 0,
      textStyle: { color: t.muted, fontSize: 11 },
      itemWidth: 14,
      itemHeight: 8,
    },
    grid: {
      left: 52,
      right: 20,
      top: 38,
      bottom: 36,
      containLabel: false,
    },
  };
}

export function axisStyle(theme: ThemeMode, name?: string) {
  const t = getChartTokens(theme);
  return {
    name,
    nameTextStyle: { color: t.muted, fontSize: 11, padding: [0, 0, 4, 0] },
    axisLabel: {
      color: t.muted,
      fontSize: 11,
      fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace",
    },
    axisLine: { lineStyle: { color: t.axisLine } },
    axisTick: { lineStyle: { color: t.axisLine } },
    splitLine: { lineStyle: { color: t.gridLine, type: 'dashed' as const } },
  };
}
