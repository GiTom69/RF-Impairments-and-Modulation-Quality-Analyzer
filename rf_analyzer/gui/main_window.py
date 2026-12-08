from __future__ import annotations

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import extract_symbols
from rf_analyzer.gui.chain_panel import disambiguate_block_names
from rf_analyzer.gui.controls_panel import render_controls
from rf_analyzer.gui.plots_panel import render_information_chain, render_metrics, render_visualizations
from rf_analyzer.utils.fft_utils import compute_obw_bounds, compute_power_spectrum


_PIPELINE_RESULT_CACHE_KEY = "pipeline_result_cache"


def _gray_code(value: int) -> int:
    return value ^ (value >> 1)


def _bits_per_symbol(modulation_type: str) -> int:
    return {"BPSK": 1, "QPSK": 2, "16-QAM": 4, "64-QAM": 6}[modulation_type]


def _demodulate_bits(rx_symbols: np.ndarray, modulation_type: str) -> np.ndarray:
    rx_symbols = np.asarray(rx_symbols)
    if len(rx_symbols) == 0:
        return np.array([], dtype=np.uint8)

    bps = _bits_per_symbol(modulation_type)

    if modulation_type == "BPSK":
        return (rx_symbols.real >= 0).astype(np.uint8)

    if modulation_type == "QPSK":
        bits_i = (rx_symbols.real >= 0).astype(np.uint8)
        bits_q = (rx_symbols.imag >= 0).astype(np.uint8)
        return np.column_stack((bits_i, bits_q)).reshape(-1)

    bits_per_axis = bps // 2
    levels = np.arange(-(2**bits_per_axis - 1), 2**bits_per_axis, 2, dtype=np.float64)
    gray_order = np.array([_gray_code(index) for index in range(2**bits_per_axis)], dtype=np.int64)
    thresholds = (levels[:-1] + levels[1:]) / 2.0

    m_order = 1 << bps
    scale = np.sqrt(2.0 * (m_order - 1) / 3.0)
    scaled_i = rx_symbols.real * scale
    scaled_q = rx_symbols.imag * scale

    indices_i = np.digitize(scaled_i, thresholds)
    indices_q = np.digitize(scaled_q, thresholds)
    binary_i = gray_order[indices_i]
    binary_q = gray_order[indices_q]

    shifts = np.arange(bits_per_axis - 1, -1, -1, dtype=np.int64)
    bits_i = ((binary_i[:, None] >> shifts) & 1).astype(np.uint8)
    bits_q = ((binary_q[:, None] >> shifts) & 1).astype(np.uint8)
    return np.hstack((bits_i, bits_q)).reshape(-1).astype(np.uint8)


def _compute_evm_percent(rx: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(rx), len(ref))
    if n == 0:
        return 0.0
    error = rx[:n] - ref[:n]
    ref_power = float(np.mean(np.abs(ref[:n]) ** 2))
    if ref_power <= 0.0:
        return 0.0
    return float(np.sqrt(np.mean(np.abs(error) ** 2) / ref_power) * 100.0)


def _compute_acpr_db(
    psd: np.ndarray,
    freqs: np.ndarray,
    symbol_rate_hz: float = 1e6,
) -> float:
    if len(psd) < 8 or len(freqs) != len(psd) or symbol_rate_hz <= 0:
        return 0.0
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd, dtype=np.float64)
    half_bw = 0.5 * float(symbol_rate_hz)
    main_mask = np.abs(f) <= half_bw
    left_mask = (f >= -3.0 * half_bw) & (f < -half_bw)
    right_mask = (f > half_bw) & (f <= 3.0 * half_bw)
    main = float(np.sum(p[main_mask]))
    if main <= 0.0:
        return 0.0
    left = float(np.sum(p[left_mask]))
    right = float(np.sum(p[right_mask]))
    adj = max(left, right)
    if adj <= 0.0:
        return -120.0
    return float(10.0 * np.log10((adj + 1e-18) / (main + 1e-18)))


def _compute_obw_hz(psd: np.ndarray, freqs: np.ndarray, power_fraction: float = 0.99) -> float:
    obw, _, _ = compute_obw_bounds(freqs, psd, power_threshold=power_fraction)
    return obw


def _compute_snr_db(reference: np.ndarray, observed: np.ndarray) -> float:
    n = min(len(reference), len(observed))
    if n == 0:
        return 0.0
    noise = observed[:n] - reference[:n]
    noise_power = float(np.mean(np.abs(noise) ** 2))
    signal_power = float(np.mean(np.abs(reference[:n]) ** 2))
    if signal_power <= 0.0:
        return 0.0
    if noise_power <= 1e-30:
        return float(np.inf)
    return float(10.0 * np.log10(signal_power / noise_power))


def _compute_stage_metrics(
    reference_symbols: np.ndarray,
    stage_symbols: np.ndarray,
    reference_bits: np.ndarray,
    modulation_type: str,
    spectrum_signal: np.ndarray | None = None,
    sampling_rate_hz: float = 1e6,
    symbol_rate_hz: float = 1e6,
) -> dict:
    stage_bits = _demodulate_bits(stage_symbols, modulation_type)
    n_bits = min(len(stage_bits), len(reference_bits))
    bit_errors = int(np.sum(stage_bits[:n_bits] != reference_bits[:n_bits]))
    ber = bit_errors / n_bits if n_bits else 0.0
    fft_signal = stage_symbols if spectrum_signal is None else spectrum_signal
    freqs, psd = compute_power_spectrum(fft_signal, sampling_rate=sampling_rate_hz)
    ev_percent = _compute_evm_percent(stage_symbols, reference_symbols)
    ev_ratio = max(ev_percent / 100.0, 1e-12)
    acpr_db = _compute_acpr_db(psd, freqs, symbol_rate_hz=symbol_rate_hz)
    obw_hz, obw_lower_hz, obw_upper_hz = compute_obw_bounds(freqs, psd)
    mer_db = _compute_snr_db(reference_symbols, stage_symbols)
    return {
        "freqs": freqs,
        "psd_db": 10.0 * np.log10(psd + 1e-18),
        "acpr_db": acpr_db,
        "obw_hz": obw_hz,
        "obw_bounds_hz": (obw_lower_hz, obw_upper_hz),
        "symbol_rate_hz": symbol_rate_hz,
        "metrics": {
            "evm_percent": ev_percent,
            "evm_db": float(20.0 * np.log10(ev_ratio)),
            "ber": ber,
            "snr_db": mer_db,
            "mer_db": mer_db,
        },
    }


def _build_stage_result(
    name: str,
    stage_symbols: np.ndarray,
    ideal_symbols: np.ndarray,
    reference_bits: np.ndarray,
    modulation_type: str,
    spectrum_signal: np.ndarray,
    sampling_rate_hz: float,
    symbol_rate_hz: float = 1e6,
) -> dict:
    return {
        "name": name,
        "symbols": stage_symbols,
        "ideal_symbols": ideal_symbols,
        **_compute_stage_metrics(
            ideal_symbols,
            stage_symbols,
            reference_bits,
            modulation_type,
            spectrum_signal=spectrum_signal,
            sampling_rate_hz=sampling_rate_hz,
            symbol_rate_hz=symbol_rate_hz,
        ),
    }


def _snapshot_block_controls(block) -> dict:
    """Capture effective control values for `block` normalized against its defaults."""
    snapshot = dict(block.controls)
    prefix = f"{block.instance_id}_"
    for k, v in st.session_state.items():
        if isinstance(k, str) and k.startswith(prefix):
            snapshot[k[len(prefix):]] = v
    return snapshot


def _find_first_dirty_position(chain: list, cache: list) -> int:
    """Return the index of the first block that must be recomputed."""
    limit = min(len(chain), len(cache))
    for i in range(limit):
        block = chain[i]
        entry = cache[i]
        if entry["block_type"] != block.block_type or entry["instance_id"] != block.instance_id:
            return i
        if _snapshot_block_controls(block) != entry["controls_snapshot"]:
            return i
    if len(chain) > len(cache):
        return len(cache)
    return len(chain)


def _execute_pipeline(chain: list) -> tuple[list[dict], list[str], list[str]]:
    """Execute the block pipeline with prefix caching and error isolation.

    Returns (stage_results, warnings, errors).
    """
    cache: list[dict] = st.session_state.get(_PIPELINE_RESULT_CACHE_KEY, [])
    labels = disambiguate_block_names(chain)
    dirty_from = _find_first_dirty_position(chain, cache)

    if dirty_from >= len(chain):
        trimmed = cache[: len(chain)]
        if len(trimmed) != len(cache):
            st.session_state[_PIPELINE_RESULT_CACHE_KEY] = trimmed
        results = []
        for entry in trimmed:
            if entry["stage_result"] is not None:
                entry["stage_result"]["name"] = labels.get(entry["instance_id"], entry["stage_result"]["name"])
                results.append(entry["stage_result"])
        warnings = list(trimmed[-1]["context_after"].get("warnings", [])) if trimmed else []
        return results, warnings, []

    new_cache: list[dict] = list(cache[:dirty_from])
    stage_results: list[dict] = []
    for entry in new_cache:
        if entry["stage_result"] is not None:
            entry["stage_result"]["name"] = labels.get(entry["instance_id"], entry["stage_result"]["name"])
            stage_results.append(entry["stage_result"])

    if dirty_from == 0:
        context: dict = {}
        signal = np.array([], dtype=np.complex128)
    else:
        prev = new_cache[-1]
        context = dict(prev["context_after"])
        if "warnings" in context:
            context["warnings"] = list(context["warnings"])
        signal = prev["output_signal"]

    errors: list[str] = []
    for block in chain[dirty_from:]:
        try:
            result = block.process(signal, context)
            signal = result.output_signal
        except Exception as exc:
            errors.append(f"Block '{labels[block.instance_id]}' failed: {exc}")
            break

        stage_result = None
        if block.block_type != "bit_source":
            ideal_symbols: np.ndarray = context.get("ideal_symbols", np.array([], dtype=np.complex128))
            padded_bits: np.ndarray = context.get("padded_bits", np.array([], dtype=np.uint8))
            modulation_type: str = context.get("modulation_type", "BPSK")
            sampling_rate_hz: float = float(context.get("sampling_rate_hz", 1e6))
            symbol_rate_hz: float = float(context.get("symbol_rate_hz", 1e6))

            if signal.size == 0:
                stage_symbols = ideal_symbols.copy() if ideal_symbols.size else np.array([], dtype=np.complex128)
            else:
                stage_symbols = extract_symbols(signal, context)

            spectrum_signal = signal if signal.size else stage_symbols
            stage_result = _build_stage_result(
                labels[block.instance_id],
                stage_symbols,
                ideal_symbols,
                padded_bits,
                modulation_type,
                spectrum_signal,
                sampling_rate_hz,
                symbol_rate_hz=symbol_rate_hz,
            )
            stage_result["instance_id"] = block.instance_id
            stage_results.append(stage_result)

        new_cache.append({
            "block_type": block.block_type,
            "instance_id": block.instance_id,
            "controls_snapshot": _snapshot_block_controls(block),
            "output_signal": signal,
            "context_after": dict(context),
            "stage_result": stage_result,
        })

    st.session_state[_PIPELINE_RESULT_CACHE_KEY] = new_cache
    warnings = list(context.get("warnings", []))
    return stage_results, warnings, errors


def _build_info_chain_summary(chain: list, stage_results: list[dict], cm) -> dict:
    """Build the summary dict consumed by render_information_chain()."""
    bit_source_id = cm.get_fixed_instance_id("bit_source")
    iq_mod_id = cm.get_fixed_instance_id("iq_modulator")
    channel_id = cm.get_fixed_instance_id("channel_awgn")
    adc_id = cm.get_fixed_instance_id("adc_quantizer")

    source_type = st.session_state.get(f"{bit_source_id}_source_type", "Random") if bit_source_id else "Random"
    mod_type = st.session_state.get(f"{iq_mod_id}_modulation_type", "16-QAM") if iq_mod_id else "16-QAM"
    sps = st.session_state.get(f"{iq_mod_id}_samples_per_symbol", 8) if iq_mod_id else 8
    snr_db = st.session_state.get(f"{channel_id}_snr_db", 20) if channel_id else 20
    adc_bits = st.session_state.get(f"{adc_id}_adc_bits", 12) if adc_id else 12

    configurable = [b for b in chain if not cm.is_fixed(b.instance_id)]
    impairments_str = ", ".join(b.display_name for b in configurable) if configurable else "(no impairments)"

    final_ber = stage_results[-1]["metrics"]["ber"] if stage_results else 0.0

    return {
        "bits_source": source_type,
        "iq_modulator": f"{mod_type}, SPS={sps}",
        "impairments": impairments_str,
        "channel": f"SNR={snr_db} dB",
        "adc": f"{adc_bits} bits",
        "bits_dest": f"BER={final_ber:.3e}",
    }


def run_app() -> None:
    from rf_analyzer.chain.manager import ChainManager
    from rf_analyzer.gui.bank_panel import render_bank
    from rf_analyzer.gui.chain_panel import render_chain

    st.set_page_config(layout="wide", page_title="RF Analyzer")
    st.title("RF Impairments & Modulation Quality Analyzer")

    cm = ChainManager()
    chain = cm.get_chain()
    stage_results, warnings, errors = _execute_pipeline(chain)

    for warn in warnings:
        st.warning(warn)
    for err in errors:
        st.error(err)

    render_bank(cm)
    render_chain(cm)
    render_visualizations(stage_results)
    render_metrics(stage_results)

    if stage_results:
        render_information_chain(_build_info_chain_summary(chain, stage_results, cm))

    render_controls(cm)
