import { useLayoutEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  ChevronRight,
  GripVertical,
  Moon,
  Plus,
  Sun,
  X,
} from 'lucide-react';
import { ChainMetricsChart } from './components/ChainMetricsChart';
import { ConstellationPlot } from './components/ConstellationPlot';
import { MetricsTable } from './components/MetricsTable';
import { SettingsDock } from './components/SettingsDock';
import { SpectrumPlot } from './components/SpectrumPlot';
import { usePipeline } from './usePipeline';
import type { RegistryBlock } from './types';

const CATEGORY_ORDER = ['Pulse Shaping', 'RF Impairments'];

export default function App() {
  const {
    connected,
    registry,
    state,
    rttMs,
    addBlock,
    removeBlock,
    moveBlock,
    reorderBlock,
    selectBlock,
    setViz,
    setParam,
  } = usePipeline();

  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [showObw, setShowObw] = useState(true);
  const [showAcpr, setShowAcpr] = useState(true);
  const [showIdeal, setShowIdeal] = useState(true);
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const [dropTargetId, setDropTargetId] = useState<string | null>(null);

  useLayoutEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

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

  const selectedBlock = useMemo(() => {
    if (!state || !state.selected_block_id) return null;
    return state.chain.find((b) => b.instance_id === state.selected_block_id) ?? null;
  }, [state]);

  const configurableIds = useMemo(
    () => (state ? state.chain.filter((b) => !b.is_fixed).map((b) => b.instance_id) : []),
    [state]
  );

  const visibleStages = useMemo(
    () =>
      state
        ? state.stages.filter((s) => s.viz.spectrum || s.viz.constellation || s.viz.metrics)
        : [],
    [state]
  );

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Instrument Bar */}
      <header
        className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-3"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2.5">
          <Activity size={18} strokeWidth={2} style={{ color: 'var(--accent-signal)' }} />
          <h1 className="text-sm font-semibold tracking-tight m-0">
            RF Impairments &amp; Modulation Quality Analyzer
          </h1>
          <span
            className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-mono-num"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
              color: connected ? 'var(--accent-impairment)' : 'var(--accent-ideal)',
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{
                backgroundColor: connected ? 'var(--accent-impairment)' : 'var(--accent-ideal)',
              }}
            />
            {connected && state ? `${state.compute_ms.toFixed(1)} ms DSP` : 'Connecting'}
            {connected && rttMs > 0 ? ` · ${rttMs.toFixed(1)} ms RTT` : ''}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {[
            { label: 'OBW', active: showObw, toggle: () => setShowObw((v) => !v) },
            { label: 'ACPR', active: showAcpr, toggle: () => setShowAcpr((v) => !v) },
            { label: 'Ideal', active: showIdeal, toggle: () => setShowIdeal((v) => !v) },
          ].map((item) => (
            <button
              key={item.label}
              type="button"
              onClick={item.toggle}
              className="px-2.5 py-1 rounded text-xs font-medium cursor-pointer transition-colors"
              style={{
                backgroundColor: item.active
                  ? 'color-mix(in srgb, var(--accent-signal) 18%, transparent)'
                  : 'var(--bg-elevated)',
                border: `1px solid ${item.active ? 'var(--accent-signal)' : 'var(--border-subtle)'}`,
                color: item.active ? 'var(--accent-signal)' : 'var(--text-secondary)',
              }}
            >
              {item.label}
            </button>
          ))}

          <button
            type="button"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            aria-label="Toggle color theme"
            className="p-1.5 rounded cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            {theme === 'dark' ? <Sun size={15} strokeWidth={1.75} /> : <Moon size={15} strokeWidth={1.75} />}
          </button>
        </div>
      </header>

      <main className="flex-1 p-4 flex flex-col gap-4 max-w-[1800px] w-full mx-auto">
        {/* Warnings / Errors */}
        {state && (state.warnings.length > 0 || state.errors.length > 0) && (
          <div className="flex flex-col gap-2">
            {state.warnings.map((w, i) => (
              <div
                key={`w-${i}`}
                className="flex items-center gap-2 px-3 py-2 rounded text-xs"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--accent-warn) 12%, transparent)',
                  border: '1px solid var(--accent-warn)',
                  color: 'var(--text-primary)',
                }}
              >
                <AlertTriangle size={14} style={{ color: 'var(--accent-warn)' }} />
                {w}
              </div>
            ))}
            {state.errors.map((err, i) => (
              <div
                key={`e-${i}`}
                className="flex items-center gap-2 px-3 py-2 rounded text-xs"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--accent-ideal) 12%, transparent)',
                  border: '1px solid var(--accent-ideal)',
                  color: 'var(--text-primary)',
                }}
              >
                <AlertTriangle size={14} style={{ color: 'var(--accent-ideal)' }} />
                {err}
              </div>
            ))}
          </div>
        )}

        {/* Block Bank */}
        <section
          className="rounded-lg px-4 py-3 flex flex-wrap items-center gap-x-6 gap-y-2"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
            Block Bank
          </span>
          {bankCategories.map(({ category, blocks }) => (
            <div key={category} className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>
                {category}:
              </span>
              {blocks.map((blk) => (
                <button
                  key={blk.block_type}
                  type="button"
                  onClick={() => addBlock(blk.block_type)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium cursor-pointer transition-colors"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--text-primary)',
                  }}
                >
                  <Plus
                    size={13}
                    strokeWidth={2}
                    style={{
                      color:
                        category === 'Pulse Shaping'
                          ? 'var(--accent-shaping)'
                          : 'var(--accent-impairment)',
                    }}
                  />
                  {blk.display_name}
                </button>
              ))}
            </div>
          ))}
        </section>

        {/* Horizontal Signal Chain (with Drag-and-Drop Reordering on Configurable Blocks) */}
        <section
          className="rounded-lg p-3 overflow-x-auto"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <div className="flex items-stretch gap-2 min-w-max">
            {(state?.chain ?? []).map((blk, idx) => {
              const isSelected = state?.selected_block_id === blk.instance_id;
              const cfgIdx = configurableIds.indexOf(blk.instance_id);
              const isDragging = draggedId === blk.instance_id;
              const isDropTarget = dropTargetId === blk.instance_id && draggedId !== blk.instance_id;
              const accent = blk.is_fixed
                ? 'var(--border-strong)'
                : blk.bank_category === 'Pulse Shaping'
                  ? 'var(--accent-shaping)'
                  : 'var(--accent-impairment)';

              return (
                <div key={blk.instance_id} className="flex items-center gap-2">
                  <div
                    draggable={!blk.is_fixed}
                    onDragStart={(e) => {
                      if (blk.is_fixed) return;
                      setDraggedId(blk.instance_id);
                      e.dataTransfer.effectAllowed = 'move';
                      e.dataTransfer.setData('text/plain', blk.instance_id);
                    }}
                    onDragOver={(e) => {
                      if (blk.is_fixed || !draggedId || draggedId === blk.instance_id) return;
                      e.preventDefault();
                      e.dataTransfer.dropEffect = 'move';
                      if (dropTargetId !== blk.instance_id) setDropTargetId(blk.instance_id);
                    }}
                    onDragLeave={() => {
                      if (dropTargetId === blk.instance_id) setDropTargetId(null);
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      const sourceId = draggedId || e.dataTransfer.getData('text/plain');
                      if (!blk.is_fixed && sourceId && sourceId !== blk.instance_id && cfgIdx >= 0) {
                        reorderBlock(sourceId, cfgIdx);
                      }
                      setDraggedId(null);
                      setDropTargetId(null);
                    }}
                    onDragEnd={() => {
                      setDraggedId(null);
                      setDropTargetId(null);
                    }}
                    onClick={() => selectBlock(blk.instance_id)}
                    className={`w-48 rounded-md p-2.5 flex flex-col gap-2 transition-all ${
                      blk.is_fixed ? 'cursor-pointer' : 'cursor-grab active:cursor-grabbing'
                    }`}
                    style={{
                      backgroundColor: isSelected ? 'var(--bg-hover)' : 'var(--bg-elevated)',
                      border: `1.5px solid ${
                        isDropTarget
                          ? 'var(--accent-warn)'
                          : isSelected
                            ? 'var(--accent-signal)'
                            : accent
                      }`,
                      opacity: isDragging ? 0.45 : 1,
                    }}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <div className="flex items-center gap-1 min-w-0">
                        {!blk.is_fixed && (
                          <GripVertical
                            size={13}
                            strokeWidth={1.75}
                            className="shrink-0"
                            style={{ color: 'var(--text-muted)' }}
                          />
                        )}
                        <span className="text-xs font-semibold truncate">{blk.display_name}</span>
                      </div>
                      {!blk.is_fixed && (
                        <div className="flex items-center gap-0.5 shrink-0" onClick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            disabled={cfgIdx <= 0}
                            onClick={() => moveBlock(blk.instance_id, 'up')}
                            aria-label={`Move ${blk.display_name} earlier`}
                            className="p-0.5 rounded disabled:opacity-30 cursor-pointer"
                            style={{ color: 'var(--text-secondary)' }}
                          >
                            <ArrowLeft size={13} strokeWidth={1.75} />
                          </button>
                          <button
                            type="button"
                            disabled={cfgIdx >= configurableIds.length - 1}
                            onClick={() => moveBlock(blk.instance_id, 'down')}
                            aria-label={`Move ${blk.display_name} later`}
                            className="p-0.5 rounded disabled:opacity-30 cursor-pointer"
                            style={{ color: 'var(--text-secondary)' }}
                          >
                            <ArrowRight size={13} strokeWidth={1.75} />
                          </button>
                          <button
                            type="button"
                            onClick={() => removeBlock(blk.instance_id)}
                            aria-label={`Remove ${blk.display_name}`}
                            className="p-0.5 rounded cursor-pointer"
                            style={{ color: 'var(--accent-ideal)' }}
                          >
                            <X size={13} strokeWidth={1.75} />
                          </button>
                        </div>
                      )}
                    </div>

                    {blk.block_type !== 'bit_source' ? (
                      <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                        {(
                          [
                            ['spectrum', 'Spec'],
                            ['constellation', 'IQ'],
                            ['metrics', 'Data'],
                          ] as const
                        ).map(([key, label]) => {
                          const on = blk.viz[key];
                          return (
                            <button
                              key={key}
                              type="button"
                              onClick={() => setViz(blk.instance_id, key, !on)}
                              className="flex-1 py-0.5 rounded text-[11px] font-medium cursor-pointer transition-colors"
                              style={{
                                backgroundColor: on
                                  ? 'color-mix(in srgb, var(--accent-signal) 20%, transparent)'
                                  : 'var(--bg-surface)',
                                border: `1px solid ${on ? 'var(--accent-signal)' : 'var(--border-subtle)'}`,
                                color: on ? 'var(--accent-signal)' : 'var(--text-muted)',
                              }}
                            >
                              {label}
                            </button>
                          );
                        })}
                      </div>
                    ) : (
                      <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        Source: {String(blk.params.source_type ?? 'Random')}
                      </span>
                    )}
                  </div>

                  {state && idx < state.chain.length - 1 && (
                    <ChevronRight size={16} strokeWidth={1.75} style={{ color: 'var(--text-muted)' }} />
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Main Workspace Split: Visualizations & Metrics Progression + Pinned Settings Dock */}
        <div className="flex flex-col lg:flex-row gap-4 items-start">
          <div className="flex-1 w-full flex flex-col gap-4">
            <ChainMetricsChart stages={state?.stages ?? []} />

            {visibleStages.length === 0 ? (
              <div
                className="rounded-lg p-8 text-center text-sm"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                Enable <strong>Spec</strong>, <strong>IQ</strong>, or <strong>Data</strong> on any
                stage in the signal chain above to display live measurements.
              </div>
            ) : (
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                {visibleStages.map((stage) => (
                  <article
                    key={stage.instance_id}
                    className="rounded-lg p-4 flex flex-col gap-3"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      border: `1px solid ${
                        state?.selected_block_id === stage.instance_id
                          ? 'var(--accent-signal)'
                          : 'var(--border-subtle)'
                      }`,
                    }}
                  >
                    <div className="flex items-center justify-between">
                      <h3 className="text-sm font-semibold m-0">{stage.name}</h3>
                      <span className="font-mono-num text-[11px]" style={{ color: 'var(--text-muted)' }}>
                        EVM {stage.metrics.evm_percent.toFixed(2)}%
                      </span>
                    </div>

                    {stage.viz.spectrum && stage.freqs && stage.psd_db && (
                      <SpectrumPlot
                        freqs={stage.freqs}
                        psdDb={stage.psd_db}
                        obwHz={stage.obw_hz}
                        obwBoundsHz={stage.obw_bounds_hz}
                        acprDb={stage.acpr_db}
                        showObw={showObw}
                        showAcpr={showAcpr}
                        theme={theme}
                      />
                    )}

                    {stage.viz.constellation && stage.sym_i && stage.sym_q && (
                      <ConstellationPlot
                        symI={stage.sym_i}
                        symQ={stage.sym_q}
                        idealI={stage.ideal_i ?? []}
                        idealQ={stage.ideal_q ?? []}
                        showIdeal={showIdeal}
                        theme={theme}
                      />
                    )}

                    {stage.viz.metrics && <MetricsTable stage={stage} />}
                  </article>
                ))}
              </div>
            )}
          </div>

          <SettingsDock block={selectedBlock} registry={registry} onParamChange={setParam} />
        </div>
      </main>
    </div>
  );
}
