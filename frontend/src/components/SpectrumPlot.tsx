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
}: SpectrumPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);
  const obwRef = useRef({ showObw, obwHz, obwBoundsHz });
  obwRef.current = { showObw, obwHz, obwBoundsHz };

  // Build / rebuild uPlot instance when theme changes or container mounts
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const width = Math.max(el.clientWidth || 340, 220);
    const p = SPECTRUM_PALETTES[theme];

    const opts: uPlot.Options = {
      width,
      height: 210,
      padding: [10, 10, 0, 0],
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
          font: '10px "JetBrains Mono", monospace',
          grid: { stroke: p.grid, width: 1 },
          ticks: { stroke: p.grid, width: 1 },
          values: (_u, vals) => vals.map((v) => `${(v / 1e6).toFixed(1)}M`),
        },
        {
          stroke: p.text,
          font: '10px "JetBrains Mono", monospace',
          size: 46,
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
          width: 1.5,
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
      if (rect && rect.width > 120 && plotRef.current) {
        plotRef.current.setSize({ width: Math.floor(rect.width), height: 210 });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      u.destroy();
      plotRef.current = null;
    };
  }, [theme]);

  // Fast 60 FPS data update without destroying the uPlot canvas
  useEffect(() => {
    const u = plotRef.current;
    if (!u || freqs.length === 0) return;
    u.setData([freqs, psdDb]);
  }, [freqs, psdDb, showObw, obwHz, obwBoundsHz]);

  return (
    <div className="relative">
      <div className="flex items-center justify-between mb-1">
        <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
          Spectrum (dB/Hz)
        </span>
        <div className="flex items-center gap-2 font-mono-num text-[11px]">
          {showObw && obwHz > 0 && (
            <span style={{ color: 'var(--accent-impairment)' }}>
              OBW {(obwHz / 1e3).toFixed(1)} kHz
            </span>
          )}
          {showAcpr && (
            <span style={{ color: 'var(--accent-signal)' }}>
              ACPR {acprDb.toFixed(2)} dB
            </span>
          )}
        </div>
      </div>
      <div ref={containerRef} className="w-full overflow-hidden rounded" />
    </div>
  );
}
