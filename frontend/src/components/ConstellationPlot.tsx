import { useEffect, useRef } from 'react';

interface ConstellationPlotProps {
  symI: number[];
  symQ: number[];
  idealI: number[];
  idealQ: number[];
  showIdeal: boolean;
  theme: 'dark' | 'light';
  size?: number;
}

const PALETTES = {
  dark: {
    bg: '#0b0f14',
    grid: 'rgba(148, 163, 184, 0.14)',
    axis: 'rgba(148, 163, 184, 0.34)',
    label: '#8899ad',
    point: '#38bdf8',
    ideal: '#f87171',
  },
  light: {
    bg: '#f8fafc',
    grid: 'rgba(15, 23, 42, 0.09)',
    axis: 'rgba(15, 23, 42, 0.28)',
    label: '#475569',
    point: '#0284c7',
    ideal: '#dc2626',
  },
} as const;

export function ConstellationPlot({
  symI,
  symQ,
  idealI,
  idealQ,
  showIdeal,
  theme,
  size = 160,
}: ConstellationPlotProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
      canvas.width = size * dpr;
      canvas.height = size * dpr;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const p = PALETTES[theme];

    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, size, size);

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

    const pad = 16;
    const plotSize = size - pad * 2;
    const toX = (v: number) => pad + ((v + limit) / (2 * limit)) * plotSize;
    const toY = (v: number) => pad + ((limit - v) / (2 * limit)) * plotSize;

    ctx.strokeStyle = p.grid;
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

    const cx = toX(0);
    const cy = toY(0);
    ctx.strokeStyle = p.axis;
    ctx.beginPath();
    ctx.moveTo(cx, pad);
    ctx.lineTo(cx, pad + plotSize);
    ctx.moveTo(pad, cy);
    ctx.lineTo(pad + plotSize, cy);
    ctx.stroke();

    ctx.fillStyle = p.label;
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`-${limit.toFixed(1)}`, pad + 10, size - 4);
    ctx.fillText('I', cx, size - 4);
    ctx.fillText(`+${limit.toFixed(1)}`, size - pad - 10, size - 4);
    ctx.textAlign = 'left';
    ctx.fillText('Q', 4, cy + 3);

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad, pad, plotSize, plotSize);
    ctx.clip();

    ctx.fillStyle = p.point;
    ctx.globalAlpha = symI.length > 1000 ? 0.55 : 0.8;
    const r = symI.length > 1500 ? 1.25 : 1.7;
    for (let k = 0; k < symI.length; k++) {
      const px = toX(symI[k]);
      const py = toY(symQ[k]);
      ctx.fillRect(px - r, py - r, r * 2, r * 2);
    }

    if (showIdeal && idealI.length > 0) {
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = p.ideal;
      ctx.lineWidth = 1.4;
      const arm = 3.2;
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
  }, [symI, symQ, idealI, idealQ, showIdeal, theme, size]);

  return (
    <div className="flex flex-col items-center">
      <canvas
        ref={canvasRef}
        style={{
          width: size,
          height: size,
          borderRadius: 6,
          border: '1px solid var(--border-subtle)',
        }}
      />
    </div>
  );
}
