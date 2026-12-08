import { useLayoutEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  ChevronRight,
  Columns3,
  GripVertical,
  Layers,
  Moon,
  Sun,
  X,
} from 'lucide-react';
import { ChainMetricsChart } from './components/ChainMetricsChart';
import { ConstellationPlot } from './components/ConstellationPlot';
import { OverlaySpectrumPlot } from './components/OverlaySpectrumPlot';
import { SettingsDock } from './components/SettingsDock';
import { SpectrumPlot } from './components/SpectrumPlot';
import { usePipeline } from './usePipeline';
import type { StageResult } from './types';

function CompactMetrics({ stage }: { stage: StageResult }) {
  const { metrics, acpr_db, obw_hz } = stage;
  const merText = metrics.mer_is_inf
    ? '∞'
    : metrics.mer_db !== null
      ? `${metrics.mer_db.toFixed(1)}`
      : '—';
  const evmColor =
    metrics.evm_percent < 5
      ? 'var(--accent-impairment)'
      : metrics.evm_percent < 15
        ? 'var(--accent-warn)'
        : 'var(--accent-ideal)';

  return (
    <div
      className="grid grid-cols-3 gap-x-2 gap-y-1 pt-1.5 w-full"
      style={{ borderTop: '1px solid var(--border-subtle)' }}
    >
      <div className="flex flex-col">
        <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>EVM</span>
        <span className="font-mono-num text-[11px] font-medium" style={{ color: evmColor }}>
          {metrics.evm_percent.toFixed(2)}%
        </span>
      </div>
      <div className="flex flex-col">
        <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>MER dB</span>
        <span className="font-mono-num text-[11px] font-medium">{merText}</span>
      </div>
      <div className="flex flex-col">
        <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>BER</span>
        <span className="font-mono-num text-[11px] font-medium">
          {metrics.ber === 0 ? '0' : metrics.ber.toExponential(1)}
        </span>
      </div>
      <div className="flex flex-col">
        <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>EVM dB</span>
        <span className="font-mono-num text-[11px] font-medium">{metrics.evm_db.toFixed(1)}</span>
      </div>
      <div className="flex flex-col">
        <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>ACPR</span>
        <span className="font-mono-num text-[11px] font-medium">{acpr_db.toFixed(1)}</span>
      </div>
      <div className="flex flex-col">
        <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>OBW kHz</span>
        <span className="font-mono-num text-[11px] font-medium">{(obw_hz / 1e3).toFixed(0)}</span>
      </div>
    </div>
  );
}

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
  const [viewMode, setViewMode] = useState<'chain' | 'overlay'>('chain');
  const [showObw, setShowObw] = useState(true);
  const [showAcpr, setShowAcpr] = useState(true);
  const [showIdeal, setShowIdeal] = useState(true);
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const [dropTargetId, setDropTargetId] = useState<string | null>(null);

  useLayoutEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const selectedBlock = useMemo(() => {
    if (!state || !state.selected_block_id) return null;
    return state.chain.find((b) => b.instance_id === state.selected_block_id) ?? null;
  }, [state]);

  const configurableIds = useMemo(
    () => (state ? state.chain.filter((b) => !b.is_fixed).map((b) => b.instance_id) : []),
    [state]
  );

  const stageById = useMemo(() => {
    const map = new Map<string, StageResult>();
    for (const s of state?.stages ?? []) {
      map.set(s.instance_id, s);
    }
    return map;
  }, [state]);

  return (
    <div className="min-h-dvh lg:h-dvh lg:overflow-hidden flex flex-col">
      {/* Top Instrument Bar (44px) */}
      <header
        className="h-11 shrink-0 px-3 flex items-center justify-between gap-3"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <Activity size={17} strokeWidth={2} className="shrink-0" style={{ color: 'var(--accent-signal)' }} />
          <h1 className="text-xs sm:text-sm font-semibold tracking-tight m-0 truncate">
            RF Impairments &amp; Modulation Quality Analyzer
          </h1>
          <span
            className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-mono-num shrink-0"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
              color: connected ? 'var(--accent-impairment)' : 'var(--accent-ideal)',
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full shrink-0"
              style={{
                backgroundColor: connected ? 'var(--accent-impairment)' : 'var(--accent-ideal)',
              }}
            />
            {connected && state ? `${state.compute_ms.toFixed(1)} ms` : 'Connecting'}
            {connected && rttMs > 0 ? ` · ${rttMs.toFixed(1)} ms RTT` : ''}
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {/* Chain Columns vs Overlay Spectrum Segmented Switch */}
          <div
            className="inline-flex rounded p-0.5"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <button
              type="button"
              onClick={() => setViewMode('chain')}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: viewMode === 'chain' ? 'var(--bg-surface)' : 'transparent',
                color: viewMode === 'chain' ? 'var(--accent-signal)' : 'var(--text-secondary)',
              }}
            >
              <Columns3 size={12} strokeWidth={1.75} />
              Chain
            </button>
            <button
              type="button"
              onClick={() => setViewMode('overlay')}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: viewMode === 'overlay' ? 'var(--bg-surface)' : 'transparent',
                color: viewMode === 'overlay' ? 'var(--accent-signal)' : 'var(--text-secondary)',
              }}
            >
              <Layers size={12} strokeWidth={1.75} />
              Overlay
            </button>
          </div>

          {[
            { label: 'OBW', active: showObw, toggle: () => setShowObw((v) => !v) },
            { label: 'ACPR', active: showAcpr, toggle: () => setShowAcpr((v) => !v) },
            { label: 'Ideal', active: showIdeal, toggle: () => setShowIdeal((v) => !v) },
          ].map((item) => (
            <button
              key={item.label}
              type="button"
              onClick={item.toggle}
              className="px-2 py-1 rounded text-[11px] font-medium cursor-pointer transition-colors"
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
            {theme === 'dark' ? <Sun size={14} strokeWidth={1.75} /> : <Moon size={14} strokeWidth={1.75} />}
          </button>
        </div>
      </header>

      {/* Main Split: Left/Center Instrument Canvas + Right Control Dock */}
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row">
        <main className="flex-1 min-w-0 min-h-0 p-3 flex flex-col gap-3 overflow-y-auto lg:overflow-hidden">
          {/* Warnings / Errors */}
          {state && (state.warnings.length > 0 || state.errors.length > 0) && (
            <div className="flex flex-col gap-1.5 shrink-0">
              {state.warnings.map((w, i) => (
                <div
                  key={`w-${i}`}
                  className="flex items-center gap-2 px-3 py-1.5 rounded text-xs"
                  style={{
                    backgroundColor: 'color-mix(in srgb, var(--accent-warn) 12%, transparent)',
                    border: '1px solid var(--accent-warn)',
                  }}
                >
                  <AlertTriangle size={14} style={{ color: 'var(--accent-warn)' }} />
                  {w}
                </div>
              ))}
              {state.errors.map((err, i) => (
                <div
                  key={`e-${i}`}
                  className="flex items-center gap-2 px-3 py-1.5 rounded text-xs"
                  style={{
                    backgroundColor: 'color-mix(in srgb, var(--accent-ideal) 12%, transparent)',
                    border: '1px solid var(--accent-ideal)',
                  }}
                >
                  <AlertTriangle size={14} style={{ color: 'var(--accent-ideal)' }} />
                  {err}
                </div>
              ))}
            </div>
          )}

          {/* Upper Pane (~62%): Unified RF Chain Strip OR Superimposed Spectrum Overlay */}
          <section
            className="flex-[1.55] min-h-[280px] lg:min-h-0 rounded-lg p-2.5 flex flex-col gap-2 overflow-hidden"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {viewMode === 'overlay' ? (
              <>
                {/* Compact Chain Selector Bar in Overlay Mode */}
                <div className="flex items-center gap-1.5 overflow-x-auto pb-1 shrink-0">
                  {(state?.chain ?? []).map((blk, idx) => {
                    const isSelected = state?.selected_block_id === blk.instance_id;
                    return (
                      <div key={blk.instance_id} className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => selectBlock(blk.instance_id)}
                          className="px-2.5 py-1 rounded text-xs font-medium cursor-pointer"
                          style={{
                            backgroundColor: isSelected ? 'var(--bg-hover)' : 'var(--bg-elevated)',
                            border: `1px solid ${isSelected ? 'var(--accent-signal)' : 'var(--border-subtle)'}`,
                            color: 'var(--text-primary)',
                          }}
                        >
                          {blk.display_name}
                        </button>
                        {state && idx < state.chain.length - 1 && (
                          <ChevronRight size={13} style={{ color: 'var(--text-muted)' }} />
                        )}
                      </div>
                    );
                  })}
                </div>
                <OverlaySpectrumPlot stages={state?.stages ?? []} theme={theme} />
              </>
            ) : (
              /* Synchronized Horizontal RF Chain Columns */
              <div className="flex-1 min-h-0 flex items-stretch gap-2 overflow-x-auto overflow-y-auto pb-1">
                {(state?.chain ?? []).map((blk, idx) => {
                  const isSelected = state?.selected_block_id === blk.instance_id;
                  const cfgIdx = configurableIds.indexOf(blk.instance_id);
                  const isDragging = draggedId === blk.instance_id;
                  const isDropTarget = dropTargetId === blk.instance_id && draggedId !== blk.instance_id;
                  const stage = stageById.get(blk.instance_id);
                  const accent = blk.is_fixed
                    ? 'var(--border-strong)'
                    : blk.bank_category === 'Pulse Shaping'
                      ? 'var(--accent-shaping)'
                      : 'var(--accent-impairment)';

                  return (
                    <div key={blk.instance_id} className="flex items-stretch gap-1.5 shrink-0">
                      <article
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
                        className={`${
                          blk.block_type === 'bit_source'
                            ? 'w-11 px-1 py-2 items-center justify-center'
                            : 'w-[228px] p-2'
                        } rounded-md flex flex-col gap-2 transition-all ${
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
                        {blk.block_type === 'bit_source' ? (
                          <div
                            className="flex items-center justify-center gap-2 whitespace-nowrap select-none overflow-hidden"
                            style={{ writingMode: 'vertical-rl' }}
                            title={`${blk.display_name} — ${String(blk.params.source_type ?? 'Random')} (${String(blk.params.source_input ?? '12345')})`}
                          >
                            <span className="text-xs font-semibold tracking-wide">
                              {blk.display_name}
                            </span>
                            <span className="font-mono-num text-[10px]" style={{ color: 'var(--text-muted)' }}>
                              {String(blk.params.source_type ?? 'Random')} · 4096b
                            </span>
                          </div>
                        ) : (
                          <>
                            {/* Stage Column Header */}
                            <div className="flex items-center justify-between gap-1 shrink-0">
                              <div className="flex items-center gap-1 min-w-0">
                                {!blk.is_fixed && (
                                  <GripVertical
                                    size={13}
                                    strokeWidth={1.75}
                                    className="shrink-0"
                                    style={{ color: 'var(--text-muted)' }}
                                  />
                                )}
                                <span className="text-[11px] font-semibold truncate">{blk.display_name}</span>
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
                                    <ArrowLeft size={12} strokeWidth={1.75} />
                                  </button>
                                  <button
                                    type="button"
                                    disabled={cfgIdx >= configurableIds.length - 1}
                                    onClick={() => moveBlock(blk.instance_id, 'down')}
                                    aria-label={`Move ${blk.display_name} later`}
                                    className="p-0.5 rounded disabled:opacity-30 cursor-pointer"
                                    style={{ color: 'var(--text-secondary)' }}
                                  >
                                    <ArrowRight size={12} strokeWidth={1.75} />
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => removeBlock(blk.instance_id)}
                                    aria-label={`Remove ${blk.display_name}`}
                                    className="p-0.5 rounded cursor-pointer"
                                    style={{ color: 'var(--accent-ideal)' }}
                                  >
                                    <X size={12} strokeWidth={1.75} />
                                  </button>
                                </div>
                              )}
                            </div>

                            {/* Compact Viz Toggle Pills */}
                            <div className="flex items-center gap-1 shrink-0" onClick={(e) => e.stopPropagation()}>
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
                                    className="flex-1 py-0.5 rounded text-[10px] font-medium cursor-pointer transition-colors"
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

                            {/* Spectrum + Square IQ + Compact Metrics */}
                            {stage && blk.viz.spectrum && stage.freqs && stage.psd_db && (
                              <SpectrumPlot
                                freqs={stage.freqs}
                                psdDb={stage.psd_db}
                                obwHz={stage.obw_hz}
                                obwBoundsHz={stage.obw_bounds_hz}
                                acprDb={stage.acpr_db}
                                showObw={showObw}
                                showAcpr={showAcpr}
                                theme={theme}
                                height={126}
                              />
                            )}

                            {stage && blk.viz.constellation && stage.sym_i && stage.sym_q && (
                              <ConstellationPlot
                                symI={stage.sym_i}
                                symQ={stage.sym_q}
                                idealI={stage.ideal_i ?? []}
                                idealQ={stage.ideal_q ?? []}
                                showIdeal={showIdeal}
                                theme={theme}
                                size={156}
                              />
                            )}

                            {stage && blk.viz.metrics && <CompactMetrics stage={stage} />}
                          </>
                        )}
                      </article>

                      {state && idx < state.chain.length - 1 && (
                        <div className="flex items-center">
                          <ChevronRight size={14} strokeWidth={1.75} style={{ color: 'var(--text-muted)' }} />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Lower Pane (~38%): Chain Metrics Progression Graph */}
          <div className="flex-1 min-h-[210px] lg:min-h-0 flex flex-col">
            <ChainMetricsChart stages={state?.stages ?? []} />
          </div>
        </main>

        {/* Pinned Right Control Dock (Block Bank + Selected Block Settings) */}
        <SettingsDock
          block={selectedBlock}
          preview={state?.selected_preview ?? null}
          registry={registry}
          onAddBlock={addBlock}
          onParamChange={setParam}
        />
      </div>
    </div>
  );
}
