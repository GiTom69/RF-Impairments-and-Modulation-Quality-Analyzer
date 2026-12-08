import { useRef, useState } from 'react';
import type { BlockPreview } from '../types';

interface BlockPreviewWidgetProps {
  instanceId: string;
  preview: BlockPreview;
  onParamChange: (instanceId: string, name: string, value: number) => void;
}

function SsbProfileEditor({
  instanceId,
  decades,
  onParamChange,
}: {
  instanceId: string;
  decades: { key: string; label: string; freq_hz: number; db: number }[];
  onParamChange: (instanceId: string, name: string, value: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [draggingKey, setDraggingKey] = useState<string | null>(null);

  const w = 256;
  const h = 144;
  const padL = 32;
  const padR = 12;
  const padT = 14;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minDb = -150;
  const maxDb = 0;
  const xAt = (i: number) => padL + (i / Math.max(decades.length - 1, 1)) * plotW;
  const yAt = (db: number) => padT + ((maxDb - db) / (maxDb - minDb)) * plotH;

  const updateFromClientY = (key: string, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const relY = ((clientY - rect.top) / rect.height) * h;
    const frac = Math.max(0, Math.min(1, (relY - padT) / plotH));
    const dbVal = Math.round(maxDb - frac * (maxDb - minDb));
    onParamChange(instanceId, key, dbVal);
  };

  const polyPoints = decades
    .map((d, i) => `${xAt(i).toFixed(1)},${yAt(d.db).toFixed(1)}`)
    .join(' ');

  return (
    <div
      className="rounded-md p-2 flex flex-col gap-1"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-semibold" style={{ color: 'var(--text-secondary)' }}>
          SSB Phase Noise (Drag Nodes)
        </span>
        <span className="font-mono-num text-[9px]" style={{ color: 'var(--text-muted)' }}>
          dBc/Hz
        </span>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto block select-none touch-none"
        onPointerMove={(e) => {
          if (draggingKey) updateFromClientY(draggingKey, e.clientY);
        }}
        onPointerUp={() => setDraggingKey(null)}
        onPointerCancel={() => setDraggingKey(null)}
      >
        {[0, -50, -100, -150].map((tick) => {
          const y = yAt(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="var(--grid-line)" strokeWidth={1} />
              <text
                x={padL - 4}
                y={y + 3}
                textAnchor="end"
                fill="var(--text-muted)"
                fontSize={8.5}
                fontFamily='"JetBrains Mono", monospace'
              >
                {tick}
              </text>
            </g>
          );
        })}

        <polyline
          fill="none"
          stroke="var(--accent-signal)"
          strokeWidth={1.75}
          points={polyPoints}
        />

        {decades.map((d, i) => {
          const cx = xAt(i);
          const cy = yAt(d.db);
          const active = draggingKey === d.key;
          return (
            <g key={d.key}>
              <line
                x1={cx}
                y1={padT}
                x2={cx}
                y2={padT + plotH}
                stroke="var(--grid-line)"
                strokeDasharray="2 2"
              />
              <circle
                cx={cx}
                cy={cy}
                r={active ? 6.5 : 5}
                fill={active ? 'var(--accent-warn)' : 'var(--bg-surface)'}
                stroke={active ? 'var(--accent-warn)' : 'var(--accent-signal)'}
                strokeWidth={2}
                className="cursor-ns-resize"
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingKey(d.key);
                  updateFromClientY(d.key, e.clientY);
                }}
              >
                <title>{`${d.label}: ${d.db} dBc/Hz`}</title>
              </circle>
              <text
                x={cx}
                y={h - 6}
                textAnchor="middle"
                fill="var(--text-secondary)"
                fontSize={8}
                fontFamily='"JetBrains Mono", monospace'
              >
                {d.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function AmAmPreview({
  pinDb,
  poutDb,
  linearDb,
}: {
  pinDb: number[];
  poutDb: number[];
  linearDb: number[];
}) {
  const w = 256;
  const h = 136;
  const padL = 30;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minX = -20;
  const maxX = 12;
  const minY = -20;
  const maxY = 15;
  const xAt = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const yAt = (y: number) => padT + ((maxY - Math.max(minY, Math.min(maxY, y))) / (maxY - minY)) * plotH;

  const curvePts = pinDb.map((x, i) => `${xAt(x).toFixed(1)},${yAt(poutDb[i]).toFixed(1)}`).join(' ');
  const linPts = pinDb.map((x, i) => `${xAt(x).toFixed(1)},${yAt(linearDb[i]).toFixed(1)}`).join(' ');

  return (
    <div
      className="rounded-md p-2 flex flex-col gap-1"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-semibold" style={{ color: 'var(--text-secondary)' }}>
          AM-AM Transfer (Pout vs Pin)
        </span>
        <span className="font-mono-num text-[9px]" style={{ color: 'var(--text-muted)' }}>
          dBr
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
        {[-20, -10, 0, 10].map((tick) => (
          <g key={tick}>
            <line x1={padL} y1={yAt(tick)} x2={w - padR} y2={yAt(tick)} stroke="var(--grid-line)" />
            <text
              x={padL - 4}
              y={yAt(tick) + 3}
              textAnchor="end"
              fill="var(--text-muted)"
              fontSize={8.5}
              fontFamily='"JetBrains Mono", monospace'
            >
              {tick}
            </text>
          </g>
        ))}
        {/* Nominal 0 dBr operating line */}
        <line
          x1={xAt(0)}
          y1={padT}
          x2={xAt(0)}
          y2={padT + plotH}
          stroke="var(--axis-line)"
          strokeDasharray="2 2"
        />
        <polyline fill="none" stroke="var(--text-muted)" strokeWidth={1} strokeDasharray="3 3" points={linPts} />
        <polyline fill="none" stroke="var(--accent-impairment)" strokeWidth={1.8} points={curvePts} />
        {[-20, -10, 0, 10].map((tick) => (
          <text
            key={`x-${tick}`}
            x={xAt(tick)}
            y={h - 6}
            textAnchor="middle"
            fill="var(--text-muted)"
            fontSize={8.5}
            fontFamily='"JetBrains Mono", monospace'
          >
            {tick}
          </text>
        ))}
      </svg>
    </div>
  );
}

function ImpulsePreview({ tSym, taps }: { tSym: number[]; taps: number[] }) {
  const w = 256;
  const h = 124;
  const padL = 28;
  const padR = 10;
  const padT = 10;
  const padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minX = tSym.length ? Math.min(...tSym) : -4;
  const maxX = tSym.length ? Math.max(...tSym) : 4;
  const minY = taps.length ? Math.min(-0.15, Math.min(...taps) * 1.15) : -0.2;
  const maxY = taps.length ? Math.max(0.2, Math.max(...taps) * 1.15) : 1.0;

  const xAt = (x: number) => padL + ((x - minX) / (maxX - minX || 1)) * plotW;
  const yAt = (y: number) => padT + ((maxY - y) / (maxY - minY || 1)) * plotH;
  const pts = tSym.map((x, i) => `${xAt(x).toFixed(1)},${yAt(taps[i]).toFixed(1)}`).join(' ');

  return (
    <div
      className="rounded-md p-2 flex flex-col gap-1"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-semibold" style={{ color: 'var(--text-secondary)' }}>
          Impulse Response h(t/Ts)
        </span>
        <span className="font-mono-num text-[9px]" style={{ color: 'var(--text-muted)' }}>
          {taps.length} taps
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block">
        <line x1={padL} y1={yAt(0)} x2={w - padR} y2={yAt(0)} stroke="var(--axis-line)" />
        <line x1={xAt(0)} y1={padT} x2={xAt(0)} y2={padT + plotH} stroke="var(--grid-line)" strokeDasharray="2 2" />
        <polyline fill="none" stroke="var(--accent-shaping)" strokeWidth={1.75} points={pts} />
        <text x={padL} y={h - 5} fill="var(--text-muted)" fontSize={8} fontFamily='"JetBrains Mono", monospace'>
          {minX.toFixed(0)}T
        </text>
        <text x={xAt(0)} y={h - 5} textAnchor="middle" fill="var(--text-muted)" fontSize={8} fontFamily='"JetBrains Mono", monospace'>
          0
        </text>
        <text x={w - padR} y={h - 5} textAnchor="end" fill="var(--text-muted)" fontSize={8} fontFamily='"JetBrains Mono", monospace'>
          +{maxX.toFixed(0)}T
        </text>
      </svg>
    </div>
  );
}

export function BlockPreviewWidget({ instanceId, preview, onParamChange }: BlockPreviewWidgetProps) {
  if (preview.kind === 'ssb_profile') {
    return (
      <SsbProfileEditor
        instanceId={instanceId}
        decades={preview.decades}
        onParamChange={onParamChange}
      />
    );
  }
  if (preview.kind === 'am_am') {
    return (
      <AmAmPreview
        pinDb={preview.pin_db}
        poutDb={preview.pout_db}
        linearDb={preview.linear_db}
      />
    );
  }
  return <ImpulsePreview tSym={preview.t_sym} taps={preview.taps} />;
}
