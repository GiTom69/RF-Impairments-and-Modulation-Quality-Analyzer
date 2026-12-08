import { SlidersHorizontal } from 'lucide-react';
import type { ChainBlock, RegistryBlock } from '../types';

interface SettingsDockProps {
  block: ChainBlock | null;
  registry: RegistryBlock[];
  onParamChange: (instanceId: string, name: string, value: string | number) => void;
}

export function SettingsDock({ block, registry, onParamChange }: SettingsDockProps) {
  const schema = block
    ? registry.find((r) => r.block_type === block.block_type)?.controls ?? []
    : [];

  return (
    <aside
      className="w-full lg:w-72 shrink-0 rounded-lg p-4 flex flex-col gap-4 h-fit lg:sticky lg:top-4"
      style={{
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div className="flex items-center gap-2 pb-2" style={{ borderBottom: '1px solid var(--border-subtle)' }}>
        <SlidersHorizontal size={16} strokeWidth={1.75} style={{ color: 'var(--accent-signal)' }} />
        <h2 className="text-sm font-semibold m-0">
          {block ? block.display_name : 'Block Settings'}
        </h2>
      </div>

      {!block ? (
        <p className="text-xs m-0" style={{ color: 'var(--text-secondary)' }}>
          Select any block in the signal chain to inspect and tune its parameters live.
        </p>
      ) : schema.length === 0 ? (
        <p className="text-xs m-0" style={{ color: 'var(--text-secondary)' }}>
          This block has no configurable parameters.
        </p>
      ) : (
        <div className="flex flex-col gap-4">
          {schema.map((ctrl) => {
            const val = block.params[ctrl.name] ?? ctrl.default;

            if (ctrl.type === 'select') {
              return (
                <label key={ctrl.name} className="flex flex-col gap-1.5">
                  <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                    {ctrl.label}
                  </span>
                  <select
                    value={String(val)}
                    onChange={(e) => onParamChange(block.instance_id, ctrl.name, e.target.value)}
                    className="rounded px-2.5 py-1.5 text-xs font-medium cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-elevated)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    {(ctrl.options ?? []).map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                </label>
              );
            }

            if (ctrl.type === 'slider') {
              const numVal = Number(val);
              return (
                <div key={ctrl.name} className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                      {ctrl.label}
                    </span>
                    <span className="font-mono-num text-xs font-medium" style={{ color: 'var(--accent-signal)' }}>
                      {Number.isInteger(ctrl.step ?? 1) ? numVal.toFixed(0) : numVal.toFixed(2)}
                      {ctrl.unit ? ` ${ctrl.unit}` : ''}
                    </span>
                  </div>
                  <input
                    type="range"
                    className="rf-slider"
                    min={ctrl.min ?? 0}
                    max={ctrl.max ?? 100}
                    step={ctrl.step ?? 1}
                    value={numVal}
                    onChange={(e) => onParamChange(block.instance_id, ctrl.name, Number(e.target.value))}
                  />
                </div>
              );
            }

            if (ctrl.type === 'number') {
              return (
                <label key={ctrl.name} className="flex flex-col gap-1.5">
                  <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                    {ctrl.label}
                  </span>
                  <input
                    type="number"
                    min={ctrl.min}
                    max={ctrl.max}
                    step={ctrl.step ?? 1}
                    value={Number(val)}
                    onChange={(e) => onParamChange(block.instance_id, ctrl.name, Number(e.target.value))}
                    className="rounded px-2.5 py-1.5 text-xs font-mono-num"
                    style={{
                      backgroundColor: 'var(--bg-elevated)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </label>
              );
            }

            return (
              <label key={ctrl.name} className="flex flex-col gap-1.5">
                <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
                  {ctrl.label}
                </span>
                <input
                  type="text"
                  value={String(val)}
                  onChange={(e) => onParamChange(block.instance_id, ctrl.name, e.target.value)}
                  className="rounded px-2.5 py-1.5 text-xs font-mono-num"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                />
              </label>
            );
          })}
        </div>
      )}
    </aside>
  );
}
