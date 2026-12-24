import { useEffect, useRef } from 'react';
import * as echarts from 'echarts/core';
import { BarChart, LineChart, ScatterChart, HeatmapChart } from 'echarts/charts';
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  MarkLineComponent,
  MarkAreaComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { ECharts, EChartsOption, ECElementEvent } from 'echarts';

echarts.use([
  BarChart,
  LineChart,
  ScatterChart,
  HeatmapChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  MarkLineComponent,
  MarkAreaComponent,
  CanvasRenderer,
]);

export interface EChartBoxProps {
  option: EChartsOption;
  height?: number | string;
  onClick?: (params: ECElementEvent) => void;
  className?: string;
}

export function EChartBox({ option, height = 300, onClick, className }: EChartBoxProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<ECharts | null>(null);
  const clickRef = useRef(onClick);
  clickRef.current = onClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const instance = echarts.init(el, undefined, { renderer: 'canvas' }) as unknown as ECharts;
    chartRef.current = instance;

    const handleClick = (params: ECElementEvent) => {
      clickRef.current?.(params);
    };
    instance.on('click', handleClick);

    const observer = new ResizeObserver(() => {
      if (!instance.isDisposed()) {
        instance.resize();
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      instance.off('click', handleClick);
      if (!instance.isDisposed()) {
        instance.dispose();
      }
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    const instance = chartRef.current;
    if (!instance || instance.isDisposed()) return;
    instance.setOption(option, { notMerge: true, lazyUpdate: false });
  }, [option]);

  return (
    <div
      ref={containerRef}
      className={className}
      style={{
        width: '100%',
        height: typeof height === 'number' ? `${height}px` : height,
      }}
    />
  );
}
