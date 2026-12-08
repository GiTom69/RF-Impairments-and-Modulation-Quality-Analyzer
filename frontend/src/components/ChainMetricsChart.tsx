import { useState } from 'react';
import { TrendingUp } from 'lucide-react';
import type { StageResult } from '../types';

type MetricKey = 'evm_percent' | 'evm_db' | 'mer_db' | 'ber' | 'acpr_db' | 'obw_khz';

interface MetricDef {
  key: MetricKey;
  label: string;
  unit: string;
  colorVar: string;
  extract: (s: StageResult) => { value: number | null; display: string; isInf?: boolean };
}

const METRIC_DEFS: MetricDef[] = [
  {
    key: 'evm_percent',
    label: 'EVM %',
    unit: '%',
    colorVar: 'var(--accent-signal)',
    extract: (s) => ({
      value: s.metrics.evm_percent,
      display: `${s.metrics.evm_percent.toFixed(2)}%`,
    }),
  },
  {
    key: 'evm_db',
    label: 'EVM (dB)',
    unit: 'dB',
    colorVar: 'var(--accent-shaping)',
    extract: (s) => ({
      value: s.metrics.evm_db,
      display: `${s.metrics.evm_db.toFixed(1)} dB`,
    }),
  },
  {
    key: 'mer_db',
    label: 'MER / SNR',
    unit: 'dB',
    colorVar: 'var(--accent-impairment)',
    extract: (s) =>
      s.metrics.mer_is_inf || s.metrics.mer_db === null
        ? { value: null, display: '∞ dB', isInf: true }
        : { value: s.metrics.mer_db, display: `${s.metrics.mer_db.toFixed(1)} dB` },
  },
  {
    key: 'ber',
    label: 'BER',
    unit: '',
    colorVar: 'var(--accent-ideal)',
    extract: (s) => ({
      value: s.metrics.ber,
      display: s.metrics.ber === 0 ? '0' : s.metrics.ber.toExponential(1),
    }),
  },
  {
    key: 'acpr_db',
    label: 'ACPR',
    unit: 'dB',
    colorVar: 'var(--accent-warn)',
    extract: (s) => ({
      value: s.acpr_db,
      display: `${s.acpr_db.toFixed(1)} dB`,
    }),
  },
  {
    key: 'obw_khz',
    label: 'OBW (99%)',
    unit: 'kHz',
    colorVar: 'var(--accent-signal)',
    extract: (s) => ({
      value: s.obw_hz / 1e3,
      display: `${(s.obw_hz / 1e3).toFixed(0)} kHz`,
    }),
  },
];

interface ChainMetricsChartProps {
  stages: StageResult[];
}

function MetricSubplot({ def, stages }: { def: MetricDef; stages: StageResult[] }) {
  const points = stages.map((s) => ({ name: s.name, ...def.extract(s) }));
  const finiteVals = points
    .map((p) => p.value)
    .filter((v): v is number => v !== null && Number.isFinite(v));

  let minVal = finiteVals.length ? Math.min(...finiteVals) : 0;
  let maxVal = finiteVals.length ? Math.max(...finiteVals) : 1;
  if (Math.abs(maxVal - minVal) < 1e-9) {
    const pad = Math.max(Math.abs(maxVal) * 0.2, 1);
    minVal -= pad;
    maxVal += pad;
  } else {
    const pad = (maxVal - minVal) * 0.18;
    minVal -= pad;
    maxVal += pad;
  }
  if (def.key === 'evm_percent' || def.key === 'ber' || def.key === 'obw_khz') {
    minVal = Math.max(0, minVal);
  }

  const width = 560;
  const height = 148;
  const padL = 52;
  const padR = 24;
  const padT = 20;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const n = points.length;
  const xAt = (i: number) => (n <= 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);
  const yAt = (v: number | null, isInf?: boolean) => {
    if (isInf || v === null) return padT + 4;
    const t = (v - minVal) / (maxVal - minVal || 1);
    return padT + plotH * (1 - Math.max(0, Math.min(1, t)));
  };

  const coords = points.map((p, i) => ({
    ...p,
    x: xAt(i),
    y: yAt(p.value, p.isInf),
  }));

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ');
  const yTicks = [0, 0.5, 1].map((frac) => ({
    y: padT + plotH * (1 - frac),
    val: minVal + frac * (maxVal - minVal),
  }));

  return (
    <div
      className="rounded-md px-3 py-2 flex flex-col min-w-0"
      style={{
        backgroundColor: 'var(--bg-elevated)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex items-center justify-between mb-0.5">
        <span className="text-[11px] font-semibold" style={{ color: 'var(--text-primary)' }}>
          {def.label}
        </span>
        {def.unit && (
          <span className="font-mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
            {def.unit}
          </span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto max-h-[155px] block"
        role="img"
        aria-label={`${def.label} across signal chain stages`}
      >
        {yTicks.map((t, idx) => (
          <g key={idx}>
            <line
              x1={padL}
              y1={t.y}
              x2={width - padR}
              y2={t.y}
              stroke="var(--grid-line)"
              strokeWidth={1}
            />
            <text
              x={padL - 8}
              y={t.y + 3}
              textAnchor="end"
              fill="var(--text-muted)"
              fontSize={10}
              fontFamily='"JetBrains Mono", monospace'
            >
              {def.key === 'ber'
                ? t.val === 0
                  ? '0'
                  : t.val.toExponential(0)
                : t.val.toFixed(1)}
            </text>
          </g>
        ))}

        {coords.length > 1 && (
          <polyline
            fill="none"
            stroke={def.colorVar}
            strokeWidth={2}
            strokeLinejoin="round"
            points={polyline}
          />
        )}

        {coords.map((c, idx) => (
          <g key={idx}>
            <line
              x1={c.x}
              y1={padT}
              x2={c.x}
              y2={padT + plotH}
              stroke="var(--grid-line)"
              strokeDasharray="2 3"
              strokeWidth={1}
            />
            <circle
              cx={c.x}
              cy={c.y}
              r={4}
              fill="var(--bg-surface)"
              stroke={def.colorVar}
              strokeWidth={2}
            >
              <title>{`${c.name}: ${c.display}`}</title>
            </circle>
            <text
              x={c.x}
              y={Math.max(c.y - 8, 12)}
              textAnchor="middle"
              fill="var(--text-primary)"
              fontSize={10}
              fontWeight={600}
              fontFamily='"JetBrains Mono", monospace'
            >
              {c.display}
            </text>
            <text
              x={c.x}
              y={height - 8}
              textAnchor="middle"
              fill="var(--text-secondary)"
              fontSize={10}
              fontFamily='"Inter", system-ui, sans-serif'
            >
              {c.name.length > 15 ? `${c.name.slice(0, 14)}…` : c.name}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export function ChainMetricsChart({ stages }: ChainMetricsChartProps) {
  const [selected, setSelected] = useState<MetricKey[]>(['evm_percent', 'mer_db']);

  const toggleMetric = (key: MetricKey) => {
    setSelected((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  if (stages.length === 0) return null;

  const activeDefs = METRIC_DEFS.filter((d) => selected.includes(d.key));

  return (
    <section
      className="rounded-lg px-3 py-2.5 flex flex-col gap-2 min-h-0 overflow-y-auto"
      style={{
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1.5">
          <TrendingUp size={15} strokeWidth={1.75} className="shrink-0" style={{ color: 'var(--accent-signal)' }} />
          <h2 className="text-xs font-semibold m-0">Chain Metrics Progression</h2>
        </div>

        <div className="flex flex-wrap items-center gap-1">
          {METRIC_DEFS.map((def) => {
            const on = selected.includes(def.key);
            return (
              <button
                key={def.key}
                type="button"
                onClick={() => toggleMetric(def.key)}
                className="px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer transition-colors"
                style={{
                  backgroundColor: on
                    ? 'color-mix(in srgb, var(--accent-signal) 18%, transparent)'
                    : 'var(--bg-elevated)',
                  border: `1px solid ${on ? 'var(--accent-signal)' : 'var(--border-subtle)'}`,
                  color: on ? 'var(--accent-signal)' : 'var(--text-secondary)',
                }}
              >
                {def.label}
              </button>
            );
          })}
        </div>
      </div>

      {activeDefs.length === 0 ? (
        <p className="text-xs m-0 py-4 text-center" style={{ color: 'var(--text-secondary)' }}>
          Select one or more metrics above to plot progression along the signal chain.
        </p>
      ) : (
        <div
          className={`grid gap-2.5 ${
            activeDefs.length === 1
              ? 'grid-cols-1'
              : activeDefs.length === 2
                ? 'grid-cols-1 md:grid-cols-2'
                : 'grid-cols-1 md:grid-cols-2 xl:grid-cols-3'
          }`}
        >
          {activeDefs.map((def) => (
            <MetricSubplot key={def.key} def={def} stages={stages} />
          ))}
        </div>
      )}
    </section>
  );
}
