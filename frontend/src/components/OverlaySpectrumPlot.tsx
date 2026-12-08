import { useEffect, useRef } from 'react';
import uPlot from 'uplot';
import type { StageResult } from '../types';

interface OverlaySpectrumPlotProps {
  stages: StageResult[];
  theme: 'dark' | 'light';
}

const TRACE_COLORS_DARK = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#f87171', '#f472b6', '#2dd4bf'];
const TRACE_COLORS_LIGHT = ['#0284c7', '#7c3aed', '#059669', '#d97706', '#dc2626', '#db2777', '#0d9488'];

export function OverlaySpectrumPlot({ stages, theme }: OverlaySpectrumPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);

  const activeStages = stages.filter((s) => s.viz.spectrum && s.freqs && s.psd_db && s.freqs.length > 0);
  const stageKey = activeStages.map((s) => s.instance_id).join('|');
  const colors = theme === 'dark' ? TRACE_COLORS_DARK : TRACE_COLORS_LIGHT;

  useEffect(() => {
    const el = containerRef.current;
    if (!el || activeStages.length === 0) return;

    const width = Math.max(el.clientWidth || 640, 280);
    const height = Math.max(el.clientHeight || 320, 220);
    const textColor = theme === 'dark' ? '#98a7ba' : '#475569';
    const gridColor = theme === 'dark' ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.08)';

    const baseFreqs = activeStages[0].freqs!;
    const data: uPlot.AlignedData = [
      baseFreqs,
      ...activeStages.map((s) =>
        s.psd_db!.length === baseFreqs.length ? s.psd_db! : s.psd_db!.slice(0, baseFreqs.length)
      ),
    ];

    const series: uPlot.Series[] = [
      { label: 'Freq (Hz)' },
      ...activeStages.map((s, idx) => ({
        label: s.name,
        stroke: colors[idx % colors.length],
        width: 1.6,
        points: { show: false },
      })),
    ];

    const opts: uPlot.Options = {
      width,
      height,
      padding: [10, 12, 0, 0],
      legend: { show: false },
      cursor: { drag: { x: true, y: false } },
      scales: {
        x: { time: false },
        y: {
          range: (_u, min, max) => {
            if (!Number.isFinite(min) || !Number.isFinite(max)) return [-120, 0];
            const pad = Math.max((max - min) * 0.08, 3);
            const yMax = max + pad;
            const yMin = Math.max(min - pad, yMax - 120);
            return [yMin, yMax];
          },
        },
      },
      axes: [
        {
          stroke: textColor,
          font: '10px "JetBrains Mono", monospace',
          grid: { stroke: gridColor, width: 1 },
          ticks: { stroke: gridColor, width: 1 },
          values: (_u, vals) => vals.map((v) => `${(v / 1e6).toFixed(1)} MHz`),
        },
        {
          stroke: textColor,
          font: '10px "JetBrains Mono", monospace',
          size: 46,
          grid: { stroke: gridColor, width: 1 },
          ticks: { stroke: gridColor, width: 1 },
          values: (_u, vals) => vals.map((v) => `${v.toFixed(0)}`),
        },
      ],
      series,
    };

    const u = new uPlot(opts, data, el);
    plotRef.current = u;

    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 120 && rect.height > 120 && plotRef.current) {
        plotRef.current.setSize({
          width: Math.floor(rect.width),
          height: Math.floor(rect.height),
        });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      u.destroy();
      plotRef.current = null;
    };
  }, [theme, stageKey]);

  useEffect(() => {
    const u = plotRef.current;
    if (!u || activeStages.length === 0) return;
    const baseFreqs = activeStages[0].freqs!;
    const data: uPlot.AlignedData = [
      baseFreqs,
      ...activeStages.map((s) =>
        s.psd_db!.length === baseFreqs.length ? s.psd_db! : s.psd_db!.slice(0, baseFreqs.length)
      ),
    ];
    u.setData(data);
  }, [stages]);

  if (activeStages.length === 0) {
    return (
      <div className="flex-1 flex items-center justify-center text-xs" style={{ color: 'var(--text-secondary)' }}>
        Enable Spec on one or more stages to compare overlaid spectra.
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col min-h-0 gap-2">
      <div className="flex flex-wrap items-center gap-3 px-1">
        {activeStages.map((s, idx) => (
          <div key={s.instance_id} className="inline-flex items-center gap-1.5 text-xs">
            <span
              className="w-2.5 h-0.5 inline-block rounded"
              style={{ backgroundColor: colors[idx % colors.length] }}
            />
            <span className="font-medium">{s.name}</span>
            <span className="font-mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
              ACPR {s.acpr_db.toFixed(1)} dB
            </span>
          </div>
        ))}
      </div>
      <div ref={containerRef} className="flex-1 min-h-[200px] w-full overflow-hidden rounded" />
    </div>
  );
}
