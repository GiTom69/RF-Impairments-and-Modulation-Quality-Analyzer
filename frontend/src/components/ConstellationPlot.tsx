import { useEffect, useRef } from 'react';

interface ConstellationPlotProps {
  symI: number[];
  symQ: number[];
  idealI: number[];
  idealQ: number[];
  showIdeal: boolean;
  theme: 'dark' | 'light';
}

function cssVar(name: string, fallback: string): string {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

export function ConstellationPlot({
  symI,
  symQ,
  idealI,
  idealQ,
  showIdeal,
  theme,
}: ConstellationPlotProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = 220;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
      canvas.width = size * dpr;
      canvas.height = size * dpr;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const bg = cssVar('--bg-canvas', '#0b0f14');
    const grid = cssVar('--grid-line', 'rgba(148,163,184,0.14)');
    const axis = cssVar('--axis-line', 'rgba(148,163,184,0.32)');
    const labelColor = cssVar('--text-muted', '#6c7c91');
    const ptColor = cssVar('--accent-signal', '#38bdf8');
    const idealColor = cssVar('--accent-ideal', '#f87171');

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, size, size);

    // Compute symmetric auto-scaled axis limit
    let maxCoord = 1.0;
    for (let k = 0; k < symI.length; k++) {
      const ai = Math.abs(symI[k]);
      const aq = Math.abs(symQ[k]);
      if (ai > maxCoord) maxCoord = ai;
      if (aq > maxCoord) maxCoord = aq;
    }
    if (showIdeal) {
      for (let k = 0; k < idealI.length; k++) {
        const ai = Math.abs(idealI[k]);
        const aq = Math.abs(idealQ[k]);
        if (ai > maxCoord) maxCoord = ai;
        if (aq > maxCoord) maxCoord = aq;
      }
    }
    const limit = Math.max(1.2, Math.min(maxCoord * 1.15, 25.0));

    const pad = 22;
    const plotSize = size - pad * 2;
    const toX = (v: number) => pad + ((v + limit) / (2 * limit)) * plotSize;
    const toY = (v: number) => pad + ((limit - v) / (2 * limit)) * plotSize;

    // Grid lines (4x4)
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let g = 0; g <= 4; g++) {
      const pos = pad + (g / 4) * plotSize;
      ctx.moveTo(pos, pad);
      ctx.lineTo(pos, pad + plotSize);
      ctx.moveTo(pad, pos);
      ctx.lineTo(pad + plotSize, pos);
    }
    ctx.stroke();

    // Origin axes
    const cx = toX(0);
    const cy = toY(0);
    ctx.strokeStyle = axis;
    ctx.beginPath();
    ctx.moveTo(cx, pad);
    ctx.lineTo(cx, pad + plotSize);
    ctx.moveTo(pad, cy);
    ctx.lineTo(pad + plotSize, cy);
    ctx.stroke();

    // Axis limit labels
    ctx.fillStyle = labelColor;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`-${limit.toFixed(1)}`, pad + 10, size - 6);
    ctx.fillText('I', cx, size - 6);
    ctx.fillText(`+${limit.toFixed(1)}`, size - pad - 10, size - 6);
    ctx.textAlign = 'left';
    ctx.fillText('Q', 6, cy + 3);

    // Clip to plot area & draw received constellation cloud
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad, pad, plotSize, plotSize);
    ctx.clip();

    ctx.fillStyle = ptColor;
    ctx.globalAlpha = symI.length > 1000 ? 0.55 : 0.8;
    const r = symI.length > 1500 ? 1.5 : 2.1;
    for (let k = 0; k < symI.length; k++) {
      const px = toX(symI[k]);
      const py = toY(symQ[k]);
      ctx.fillRect(px - r, py - r, r * 2, r * 2);
    }

    // Ideal reference markers (crisp X)
    if (showIdeal && idealI.length > 0) {
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = idealColor;
      ctx.lineWidth = 1.6;
      const arm = 4;
      ctx.beginPath();
      for (let k = 0; k < idealI.length; k++) {
        const px = toX(idealI[k]);
        const py = toY(idealQ[k]);
        ctx.moveTo(px - arm, py - arm);
        ctx.lineTo(px + arm, py + arm);
        ctx.moveTo(px + arm, py - arm);
        ctx.lineTo(px - arm, py + arm);
      }
      ctx.stroke();
    }
    ctx.restore();
  }, [symI, symQ, idealI, idealQ, showIdeal, theme]);

  return (
    <div className="flex flex-col items-center">
      <div className="w-full flex items-center justify-between mb-1">
        <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
          IQ Constellation
        </span>
        <span className="font-mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
          {symI.length} sym
        </span>
      </div>
      <canvas
        ref={canvasRef}
        style={{
          width: 220,
          height: 220,
          borderRadius: 6,
          border: '1px solid var(--border-subtle)',
        }}
      />
    </div>
  );
}
