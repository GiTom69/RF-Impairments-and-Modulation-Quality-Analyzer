import type { StageResult } from '../types';

interface MetricsTableProps {
  stage: StageResult;
}

export function MetricsTable({ stage }: MetricsTableProps) {
  const { metrics, acpr_db, obw_hz } = stage;
  const merText = metrics.mer_is_inf
    ? '∞ dB'
    : metrics.mer_db !== null
      ? `${metrics.mer_db.toFixed(2)} dB`
      : '—';

  const evmColor =
    metrics.evm_percent < 5
      ? 'var(--accent-impairment)'
      : metrics.evm_percent < 15
        ? 'var(--accent-warn)'
        : 'var(--accent-ideal)';

  const rows = [
    { label: 'EVM', value: `${metrics.evm_percent.toFixed(3)}%`, color: evmColor },
    { label: 'EVM (dB)', value: `${metrics.evm_db.toFixed(2)} dB` },
    { label: 'MER / SNR', value: merText },
    { label: 'BER', value: metrics.ber === 0 ? '0.000000' : metrics.ber.toExponential(2) },
    { label: 'ACPR', value: `${acpr_db.toFixed(2)} dB` },
    { label: 'OBW (99%)', value: `${(obw_hz / 1e3).toFixed(1)} kHz` },
  ];

  return (
    <div
      className="grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-2 pt-2 mt-2"
      style={{ borderTop: '1px solid var(--border-subtle)' }}
    >
      {rows.map((row) => (
        <div key={row.label} className="flex flex-col">
          <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
            {row.label}
          </span>
          <span
            className="font-mono-num text-[13px] font-medium"
            style={{ color: row.color ?? 'var(--text-primary)' }}
          >
            {row.value}
          </span>
        </div>
      ))}
    </div>
  );
}
