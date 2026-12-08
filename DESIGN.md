# DESIGN.md — RF Impairments & Modulation Quality Analyzer

## Mode & Visual World
- **Surface Mode:** Operate (RF Vector Signal Analyzer / bench instrumentation tool).
- **Aesthetic:** Precision lab instrument — high-density scanability, hairline 1px borders (no soft-shadow ghost cards, no nested cards), zero decorative gradients, zero emoji icons (use `lucide-react` 1.75px stroke icons exclusively).
- **Themes:** Dark bench default (`#0b0f14` canvas, `#121821` surface, `#1a2330` elevated) + full Light mode (`#f6f8fa` canvas, `#ffffff` surface, `#eef2f6` elevated). All text >= 4.5:1 contrast.

## Typography
- **UI Labels & Controls:** `Inter`, system-ui sans-serif. No kickers or eyebrows above headings.
- **Measurements & Data (`tabular-nums`):** `JetBrains Mono`, ui-monospace — used exclusively for numeric readouts (EVM %, EVM dB, MER/SNR dB, ACPR dB, OBW kHz, BER, frequency ticks, compute latency).

## Color Tokens
- **Primary Accent (Active / Selected / Signal Trace):** `#38bdf8` (Dark) / `#0284c7` (Light)
- **Pulse Shaping Accent:** `#a78bfa` (Dark) / `#7c3aed` (Light)
- **Impairment Accent:** `#34d399` (Dark) / `#059669` (Light)
- **Ideal Constellation Reference:** `#f87171` (Dark) / `#dc2626` (Light)
- **OBW Shaded Region:** `rgba(52, 211, 153, 0.16)`
- **Warning / Pass-Fail Thresholds:** `#fbbf24` (warn), `#f87171` (error), `#34d399` (nominal)

## Layout & Interaction
1. **Top Instrument Bar:** Brand mark + title, live compute latency pill (`X.X ms`), global overlay toggles (`OBW`, `ACPR`, `Ideal`), Dark/Light theme switch.
2. **Workspace Grid:**
   - **Left/Top Strip — Block Bank:** Compact horizontal bar grouped by category (`Pulse Shaping`, `RF Impairments`) with single-click `+ Add`.
   - **Signal Chain Strip:** Horizontal left-to-right flow `[Bit Source] -> [IQ Modulator] -> [*configurable*] -> [Channel AWGN] -> [ADC Quantizer]`, click to select, `<-`/`->` reorder & `X` remove on configurable blocks, inline `Spec` / `IQ` / `Data` viz pills (omitted on `Bit Source`).
   - **Main Split:**
     - **Left/Center — Visualizations & Metrics Grid:** Synchronized per-stage cards showing `uPlot` Spectrum PSD (dB/Hz), 1:1 high-DPI HTML5 `<canvas>` IQ Constellation, and `tabular-nums` Metrics table.
     - **Right Dock — Selected Block Settings:** Always visible without scrolling; live sliders coalesced via `requestAnimationFrame` over WebSocket for 60 FPS scrubbing.
