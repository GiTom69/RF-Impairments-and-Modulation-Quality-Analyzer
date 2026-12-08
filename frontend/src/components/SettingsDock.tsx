import { useMemo } from 'react';
import { Plus, SlidersHorizontal } from 'lucide-react';
import { BlockPreviewWidget } from './BlockPreviewWidget';
import type { BlockPreview, ChainBlock, RegistryBlock } from '../types';

const CATEGORY_ORDER = ['Pulse Shaping', 'RF Impairments'];

interface SettingsDockProps {
  block: ChainBlock | null;
  preview: BlockPreview | null;
  registry: RegistryBlock[];
  onAddBlock: (blockType: string) => void;
  onParamChange: (instanceId: string, name: string, value: string | number) => void;
}

export function SettingsDock({ block, preview, registry, onAddBlock, onParamChange }: SettingsDockProps) {
  const rawSchema = block
    ? registry.find((r) => r.block_type === block.block_type)?.controls ?? []
    : [];
  const schema = block
    ? rawSchema.filter((ctrl) => {
        if (!ctrl.visible_when) return true;
        return Object.entries(ctrl.visible_when).every(([depKey, allowed]) =>
          allowed.includes(String(block.params[depKey] ?? ''))
        );
      })
    : [];

  const bankCategories = useMemo(() => {
    const map = new Map<string, RegistryBlock[]>();
    for (const blk of registry) {
      if (blk.is_fixed) continue;
      const cat = blk.bank_category || 'Other';
      const arr = map.get(cat) ?? [];
      arr.push(blk);
      map.set(cat, arr);
    }
    const keys = [
      ...CATEGORY_ORDER.filter((c) => map.has(c)),
      ...Array.from(map.keys()).filter((c) => !CATEGORY_ORDER.includes(c)).sort(),
    ];
    return keys.map((cat) => ({ category: cat, blocks: map.get(cat)! }));
  }, [registry]);

  return (
    <aside
      className="w-full lg:w-[288px] shrink-0 lg:h-full lg:overflow-y-auto flex flex-col gap-3 p-3"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderLeft: '1px solid var(--border-subtle)',
      }}
    >
      {/* Quick-Add Block Bank */}
      <div className="flex flex-col gap-2 pb-3" style={{ borderBottom: '1px solid var(--border-subtle)' }}>
        <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
          Add Stage to Chain
        </span>
        {bankCategories.map(({ category, blocks }) => (
          <div key={category} className="flex flex-col gap-1.5">
            <span className="text-[10px] font-medium uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
              {category}
            </span>
            <div className="flex flex-wrap gap-1.5">
              {blocks.map((blk) => (
                <button
                  key={blk.block_type}
                  type="button"
                  onClick={() => onAddBlock(blk.block_type)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium cursor-pointer transition-colors"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                >
                  <Plus
                    size={12}
                    strokeWidth={2}
                    className="shrink-0"
                    style={{
                      color:
                        category === 'Pulse Shaping'
                          ? 'var(--accent-shaping)'
                          : 'var(--accent-impairment)',
                    }}
                  />
                  <span>{blk.display_name}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Selected Block Settings */}
      <div className="flex flex-col gap-3">
        <div className="flex items-center gap-2">
          <SlidersHorizontal size={15} strokeWidth={1.75} className="shrink-0" style={{ color: 'var(--accent-signal)' }} />
          <h2 className="text-xs font-semibold m-0 truncate">
            {block ? block.display_name : 'Block Settings'}
          </h2>
        </div>

        {!block ? (
          <p className="text-xs m-0" style={{ color: 'var(--text-secondary)' }}>
            Click any stage column to tune its parameters live.
          </p>
        ) : schema.length === 0 ? (
          <p className="text-xs m-0" style={{ color: 'var(--text-secondary)' }}>
            This block has no configurable parameters.
          </p>
        ) : (
          <div className="flex flex-col gap-3">
            {preview && (
              <BlockPreviewWidget
                instanceId={block.instance_id}
                preview={preview}
                onParamChange={onParamChange}
              />
            )}
            {schema.map((ctrl) => {
              const val = block.params[ctrl.name] ?? ctrl.default;

              if (ctrl.type === 'select') {
                return (
                  <label key={ctrl.name} className="flex flex-col gap-1">
                    <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                      {ctrl.label}
                    </span>
                    <select
                      value={String(val)}
                      onChange={(e) => onParamChange(block.instance_id, ctrl.name, e.target.value)}
                      className="rounded px-2 py-1.5 text-xs font-medium cursor-pointer"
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
                  <div key={ctrl.name} className="flex flex-col gap-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-medium truncate" style={{ color: 'var(--text-secondary)' }}>
                        {ctrl.label}
                      </span>
                      <span className="font-mono-num text-[11px] font-medium shrink-0" style={{ color: 'var(--accent-signal)' }}>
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
                  <label key={ctrl.name} className="flex flex-col gap-1">
                    <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                      {ctrl.label}
                    </span>
                    <input
                      type="number"
                      min={ctrl.min}
                      max={ctrl.max}
                      step={ctrl.step ?? 1}
                      value={Number(val)}
                      onChange={(e) => onParamChange(block.instance_id, ctrl.name, Number(e.target.value))}
                      className="rounded px-2 py-1.5 text-xs font-mono-num"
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
                <label key={ctrl.name} className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                    {ctrl.label}
                  </span>
                  <input
                    type="text"
                    value={String(val)}
                    onChange={(e) => onParamChange(block.instance_id, ctrl.name, e.target.value)}
                    className="rounded px-2 py-1.5 text-xs font-mono-num"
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
      </div>
    </aside>
  );
}
