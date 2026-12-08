import { useEffect, useRef } from 'react';
import uPlot from 'uplot';

interface SpectrumPlotProps {
  freqs: number[];
  psdDb: number[];
  obwHz: number;
  obwBoundsHz: [number, number];
  acprDb: number;
  showObw: boolean;
  showAcpr: boolean;
  theme: 'dark' | 'light';
  height?: number;
}

const SPECTRUM_PALETTES = {
  dark: {
    trace: '#38bdf8',
    text: '#98a7ba',
    grid: 'rgba(148, 163, 184, 0.14)',
    obwFill: 'rgba(52, 211, 153, 0.16)',
  },
  light: {
    trace: '#0284c7',
    text: '#475569',
    grid: 'rgba(15, 23, 42, 0.08)',
    obwFill: 'rgba(5, 150, 105, 0.14)',
  },
} as const;

export function SpectrumPlot({
  freqs,
  psdDb,
  obwHz,
  obwBoundsHz,
  acprDb,
  showObw,
  showAcpr,
  theme,
  height = 138,
}: SpectrumPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);
  const obwRef = useRef({ showObw, obwHz, obwBoundsHz });
  obwRef.current = { showObw, obwHz, obwBoundsHz };

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const width = Math.max(el.clientWidth || 204, 160);
    const p = SPECTRUM_PALETTES[theme];

    const opts: uPlot.Options = {
      width,
      height,
      padding: [6, 6, 0, 0],
      legend: { show: false },
      cursor: {
        drag: { x: true, y: false },
      },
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
          stroke: p.text,
          font: '9px "JetBrains Mono", monospace',
          size: 20,
          grid: { stroke: p.grid, width: 1 },
          ticks: { stroke: p.grid, width: 1 },
          values: (_u, vals) => vals.map((v) => `${(v / 1e6).toFixed(1)}M`),
        },
        {
          stroke: p.text,
          font: '9px "JetBrains Mono", monospace',
          size: 34,
          grid: { stroke: p.grid, width: 1 },
          ticks: { stroke: p.grid, width: 1 },
          values: (_u, vals) => vals.map((v) => `${v.toFixed(0)}`),
        },
      ],
      series: [
        { label: 'Freq (Hz)' },
        {
          label: 'PSD (dB/Hz)',
          stroke: p.trace,
          width: 1.4,
          points: { show: false },
        },
      ],
      hooks: {
        drawSeries: [
          (u) => {
            const { showObw: active, obwHz: bw, obwBoundsHz: bounds } = obwRef.current;
            if (!active || bw <= 0) return;
            const ctx = u.ctx;
            const x0 = u.valToPos(bounds[0], 'x', true);
            const x1 = u.valToPos(bounds[1], 'x', true);
            const left = Math.max(u.bbox.left, Math.min(x0, x1));
            const right = Math.min(u.bbox.left + u.bbox.width, Math.max(x0, x1));
            if (right > left) {
              ctx.save();
              ctx.fillStyle = p.obwFill;
              ctx.fillRect(left, u.bbox.top, right - left, u.bbox.height);
              ctx.restore();
            }
          },
        ],
      },
    };

    const u = new uPlot(opts, [freqs, psdDb], el);
    plotRef.current = u;

    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 100 && plotRef.current) {
        plotRef.current.setSize({ width: Math.floor(rect.width), height });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      u.destroy();
      plotRef.current = null;
    };
  }, [theme, height]);

  useEffect(() => {
    const u = plotRef.current;
    if (!u || freqs.length === 0) return;
    u.setData([freqs, psdDb]);
  }, [freqs, psdDb, showObw, obwHz, obwBoundsHz]);

  return (
    <div className="relative w-full min-w-0">
      <div className="flex items-center justify-between mb-0.5 gap-1">
        <span className="text-[10px] font-medium truncate" style={{ color: 'var(--text-secondary)' }}>
          PSD (dB/Hz)
        </span>
        <div className="flex items-center gap-1.5 font-mono-num text-[10px] shrink-0">
          {showObw && obwHz > 0 && (
            <span style={{ color: 'var(--accent-impairment)' }}>
              {(obwHz / 1e3).toFixed(0)}k
            </span>
          )}
          {showAcpr && (
            <span style={{ color: 'var(--accent-signal)' }}>
              {acprDb.toFixed(1)}dB
            </span>
          )}
        </div>
      </div>
      <div ref={containerRef} className="w-full overflow-hidden rounded" />
    </div>
  );
}
