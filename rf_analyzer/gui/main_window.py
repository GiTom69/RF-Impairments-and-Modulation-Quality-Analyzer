import numpy as np
import streamlit as st

import rf_analyzer  # noqa: F401 — ensures bootstrap runs before ChainManager import
from rf_analyzer.gui.controls_panel import initialize_control_state, render_controls
from rf_analyzer.gui.plots_panel import render_information_chain, render_metrics, render_visualizations
from rf_analyzer.impairments.adc_quantization import quantize
from rf_analyzer.blocks.base import extract_symbols
from rf_analyzer.utils.fft_utils import compute_obw_bounds, compute_power_spectrum


_PIPELINE_RESULT_CACHE_KEY = "pipeline_result_cache"
_SOURCE_STAGE_INDEX = 0
_IMPAIRMENTS_STAGE_INDEX = 1
_CHANNEL_STAGE_INDEX = 2
_ADC_STAGE_INDEX = 3

_SOURCE_CONTROL_KEYS = {"source_type", "source_input", "modulation_type", "samples_per_symbol"}
_IMPAIRMENT_CONTROL_KEYS = {"iq_gain_mismatch_db", "iq_phase_mismatch_deg", "phase_noise_deg", "pa_1dbcp_dbm", "clipping_enabled"}
_CHANNEL_CONTROL_KEYS = {"snr_db"}
_ADC_CONTROL_KEYS = {"adc_bits"}

_PHASE_NOISE_SEED = 1234
_CHANNEL_NOISE_SEED = 5678


def _gray_code(value: int) -> int:
	return value ^ (value >> 1)


def _bits_per_symbol(modulation_type: str) -> int:
	return {"BPSK": 1, "QPSK": 2, "16-QAM": 4, "64-QAM": 6}[modulation_type]


def _int_to_bits(value: int, width: int) -> np.ndarray:
	return np.array([(value >> bit) & 1 for bit in range(width - 1, -1, -1)], dtype=np.uint8)


def _bits_to_int(bits: np.ndarray) -> int:
	result = 0
	for bit in bits:
		result = (result << 1) | int(bit)
	return result


def _pam_levels(bits_axis: np.ndarray, bits_per_axis: int) -> float:
	max_level = 2**bits_per_axis - 1
	binary = _bits_to_int(bits_axis)
	gray = _gray_code(binary)
	return float(2 * gray - max_level)


def _generate_symbols(bits: np.ndarray, modulation_type: str) -> tuple[np.ndarray, np.ndarray]:
	bps = _bits_per_symbol(modulation_type)
	padding = (-len(bits)) % bps
	if padding:
		bits = np.pad(bits, (0, padding), mode="constant")
	groups = bits.reshape(-1, bps)

	if modulation_type == "BPSK":
		symbols = (2 * groups[:, 0] - 1).astype(float).astype(np.complex128)
		return symbols, bits

	if modulation_type == "QPSK":
		i = 2 * groups[:, 0] - 1
		q = 2 * groups[:, 1] - 1
		symbols = (i + 1j * q) / np.sqrt(2)
		return symbols.astype(np.complex128), bits

	bits_per_axis = bps // 2
	levels = np.array([_pam_levels(group[:bits_per_axis], bits_per_axis) + 1j * _pam_levels(group[bits_per_axis:], bits_per_axis) for group in groups])
	avg_energy = np.mean(np.abs(levels) ** 2)
	return (levels / np.sqrt(avg_energy)).astype(np.complex128), bits


def _upsample_signal(signal: np.ndarray, samples_per_symbol: int) -> np.ndarray:
	if samples_per_symbol <= 1:
		return signal.astype(np.complex128, copy=True)
	return np.repeat(signal.astype(np.complex128), samples_per_symbol)


def _sample_symbols_from_waveform(signal: np.ndarray, samples_per_symbol: int) -> np.ndarray:
	if samples_per_symbol <= 1:
		return signal.astype(np.complex128, copy=True)
	return signal[::samples_per_symbol].astype(np.complex128, copy=False)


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


def _parse_source_bits(source_type: str, source_input: str, count: int = 4096) -> np.ndarray:
	if source_type == "Random":
		seed = None
		text = source_input.strip()
		if text:
			try:
				seed = int(text)
			except ValueError:
				seed = abs(hash(text)) % (2**32)
		rng = np.random.default_rng(seed)
		return rng.integers(0, 2, size=count, dtype=np.uint8)

	if source_type == "File":
		try:
			with open(source_input, "r", encoding="utf-8") as file:
				text = file.read()
		except OSError:
			return np.zeros(count, dtype=np.uint8)
		filtered = [char for char in text if char in ("0", "1")]
		if not filtered:
			return np.zeros(count, dtype=np.uint8)
		bits = np.array([int(char) for char in filtered], dtype=np.uint8)
		if len(bits) >= count:
			return bits[:count]
		repeats = int(np.ceil(count / len(bits)))
		return np.tile(bits, repeats)[:count]

	filtered = [char for char in source_input if char in ("0", "1")]
	if not filtered:
		return np.zeros(count, dtype=np.uint8)
	bits = np.array([int(char) for char in filtered], dtype=np.uint8)
	repeats = int(np.ceil(count / len(bits)))
	return np.tile(bits, repeats)[:count]


def _apply_iq_imbalance(signal: np.ndarray, gain_db: float, phase_deg: float) -> np.ndarray:
	gain_lin = 10 ** (gain_db / 20)
	phi = np.deg2rad(phase_deg)
	i = signal.real * gain_lin
	q = signal.imag
	q_misaligned = q * np.cos(phi) + i * np.sin(phi)
	return i + 1j * q_misaligned


def _apply_phase_noise(signal: np.ndarray, phase_deg: float, rng: np.random.Generator) -> np.ndarray:
	if phase_deg <= 0:
		return signal
	sigma = np.deg2rad(phase_deg)
	noise_phase = rng.normal(0.0, sigma, size=len(signal))
	return signal * np.exp(1j * noise_phase)


def _apply_pa_nonlinearity(signal: np.ndarray, p1dbcp_dbm: float) -> np.ndarray:
	compression = 10 ** (p1dbcp_dbm / 20)
	if compression <= 0:
		compression = 1e-9
	soft_real = compression * np.tanh(signal.real / compression)
	soft_imag = compression * np.tanh(signal.imag / compression)
	return soft_real + 1j * soft_imag


def _normalize_iq(signal: np.ndarray) -> np.ndarray:
	max_i = float(np.max(np.abs(signal.real))) if signal.size else 0.0
	max_q = float(np.max(np.abs(signal.imag))) if signal.size else 0.0
	scale_i = max(max_i, 1.0)
	scale_q = max(max_q, 1.0)
	return (signal.real / scale_i) + 1j * (signal.imag / scale_q)


def _clip_and_normalize_iq(signal: np.ndarray, clipping_enabled: bool) -> np.ndarray:
	processed_signal = signal
	if clipping_enabled:
		processed_signal = np.clip(signal.real, -1.0, 1.0) + 1j * np.clip(signal.imag, -1.0, 1.0)
	return _normalize_iq(processed_signal)


def _add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
	signal_power = np.mean(np.abs(signal) ** 2)
	if signal_power <= 0:
		return signal
	noise_power = signal_power / (10 ** (snr_db / 10))
	noise = (rng.normal(0, np.sqrt(noise_power / 2), len(signal)) + 1j * rng.normal(0, np.sqrt(noise_power / 2), len(signal)))
	return signal + noise


def _compute_evm_percent(rx: np.ndarray, ref: np.ndarray) -> float:
	n = min(len(rx), len(ref))
	if n == 0:
		return 0.0
	error = rx[:n] - ref[:n]
	ref_power = np.mean(np.abs(ref[:n]) ** 2)
	if ref_power <= 0:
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
	if signal_power <= 0:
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
		"psd_db": 10 * np.log10(psd + 1e-18),
		"acpr_db": acpr_db,
		"obw_hz": obw_hz,
		"obw_bounds_hz": (obw_lower_hz, obw_upper_hz),
		"symbol_rate_hz": symbol_rate_hz,
		"metrics": {
			"evm_percent": ev_percent,
			"evm_db": float(20 * np.log10(ev_ratio)),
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


def _get_recompute_stage_index(previous_controls: dict | None, current_controls: dict) -> int | None:
	if not previous_controls:
		return _SOURCE_STAGE_INDEX

	changed_keys = {key for key, value in current_controls.items() if previous_controls.get(key) != value}
	if not changed_keys:
		return None
	if changed_keys & _SOURCE_CONTROL_KEYS:
		return _SOURCE_STAGE_INDEX
	if changed_keys & _IMPAIRMENT_CONTROL_KEYS:
		return _IMPAIRMENTS_STAGE_INDEX
	if changed_keys & _CHANNEL_CONTROL_KEYS:
		return _CHANNEL_STAGE_INDEX
	if changed_keys & _ADC_CONTROL_KEYS:
		return _ADC_STAGE_INDEX
	return _SOURCE_STAGE_INDEX


def _compute_iq_modulator_stage(controls: dict) -> dict:
	samples_per_symbol = max(int(controls["samples_per_symbol"]), 1)
	symbol_rate_hz = 1e6
	sampling_rate_hz = symbol_rate_hz * samples_per_symbol
	tx_bits = _parse_source_bits(controls["source_type"], controls["source_input"], count=4096)
	tx_symbols, padded_bits = _generate_symbols(tx_bits, controls["modulation_type"])
	iq_modulator_waveform = _upsample_signal(tx_symbols, samples_per_symbol)
	iq_modulator_symbols = _sample_symbols_from_waveform(iq_modulator_waveform, samples_per_symbol)
	return {
		"samples_per_symbol": samples_per_symbol,
		"sampling_rate_hz": sampling_rate_hz,
		"tx_bits": tx_bits,
		"tx_symbols": tx_symbols,
		"padded_bits": padded_bits,
		"iq_modulator_waveform": iq_modulator_waveform,
		"iq_modulator_symbols": iq_modulator_symbols,
		"iq_modulator_stage": _build_stage_result(
			"IQ MODULATOR",
			iq_modulator_symbols,
			tx_symbols,
			padded_bits,
			controls["modulation_type"],
			iq_modulator_waveform,
			sampling_rate_hz,
		),
	}


def _compute_impairments_stage(
	iq_modulator_waveform: np.ndarray,
	tx_symbols: np.ndarray,
	padded_bits: np.ndarray,
	controls: dict,
	samples_per_symbol: int,
	sampling_rate_hz: float,
) -> dict:
	phase_rng = np.random.default_rng(_PHASE_NOISE_SEED)
	impaired = _apply_iq_imbalance(
		iq_modulator_waveform.copy(),
		controls["iq_gain_mismatch_db"],
		controls["iq_phase_mismatch_deg"],
	)
	impaired = _apply_phase_noise(impaired, controls["phase_noise_deg"], phase_rng)
	impairments_waveform = _apply_pa_nonlinearity(impaired, controls["pa_1dbcp_dbm"])
	impairments_waveform = _clip_and_normalize_iq(impairments_waveform, controls["clipping_enabled"])
	impairments_symbols = _sample_symbols_from_waveform(impairments_waveform, samples_per_symbol)
	return {
		"impairments_waveform": impairments_waveform,
		"impairments_symbols": impairments_symbols,
		"impairments_stage": _build_stage_result(
			"IMPARMENTS",
			impairments_symbols,
			tx_symbols,
			padded_bits,
			controls["modulation_type"],
			impairments_waveform,
			sampling_rate_hz,
		),
	}


def _compute_channel_stage(
	impairments_waveform: np.ndarray,
	tx_symbols: np.ndarray,
	padded_bits: np.ndarray,
	controls: dict,
	samples_per_symbol: int,
	sampling_rate_hz: float,
) -> dict:
	channel_rng = np.random.default_rng(_CHANNEL_NOISE_SEED)
	channel_waveform = _add_awgn(impairments_waveform, controls["snr_db"], channel_rng)
	channel_symbols = _sample_symbols_from_waveform(channel_waveform, samples_per_symbol)
	return {
		"channel_waveform": channel_waveform,
		"channel_symbols": channel_symbols,
		"channel_stage": _build_stage_result(
			"CHANNEL",
			channel_symbols,
			tx_symbols,
			padded_bits,
			controls["modulation_type"],
			channel_waveform,
			sampling_rate_hz,
		),
	}


def _compute_adc_stage(
	channel_waveform: np.ndarray,
	tx_symbols: np.ndarray,
	padded_bits: np.ndarray,
	controls: dict,
	samples_per_symbol: int,
	sampling_rate_hz: float,
) -> dict:
	rx_waveform = _quantize_complex_signal(channel_waveform, sr_hz=sampling_rate_hz, bits=controls["adc_bits"])
	rx_symbols = _sample_symbols_from_waveform(rx_waveform, samples_per_symbol)
	return {
		"rx_waveform": rx_waveform,
		"rx_symbols": rx_symbols,
		"adc_stage": _build_stage_result(
			"ADC",
			rx_symbols,
			tx_symbols,
			padded_bits,
			controls["modulation_type"],
			rx_waveform,
			sampling_rate_hz,
		),
	}


def _quantize_complex_signal(signal: np.ndarray, sr_hz: float, bits: int) -> np.ndarray:
	real = np.array([quantize(float(value), sr_hz, bits) for value in signal.real])
	imag = np.array([quantize(float(value), sr_hz, bits) for value in signal.imag])
	return real + 1j * imag


def _snapshot_block_controls(instance_id: str) -> dict:
	"""Capture all session_state values whose key starts with '<instance_id>_'."""
	prefix = instance_id + "_"
	return {k: v for k, v in st.session_state.items() if k.startswith(prefix)}


def _find_first_dirty_position(chain: list, cache: list) -> int:
	"""Return the index of the first block that must be recomputed.

	Compares the current chain (block_type + instance_id) and per-block
	control snapshots against the stored cache entries.  Returns
	len(chain) when every position is clean (nothing to recompute).
	"""
	limit = min(len(chain), len(cache))
	for i in range(limit):
		block = chain[i]
		entry = cache[i]
		if entry["block_type"] != block.block_type or entry["instance_id"] != block.instance_id:
			return i
		if _snapshot_block_controls(block.instance_id) != entry["controls_snapshot"]:
			return i
	# Chain grew longer than the cache → dirty from where the cache ends.
	if len(chain) > len(cache):
		return len(cache)
	return len(chain)  # Everything up to len(chain) is clean.


def _execute_pipeline(chain: list) -> list[dict]:
	"""Execute the block pipeline with chain-position-based caching.

	On each Streamlit rerun, finds the first block whose identity or
	controls differ from the stored cache and recomputes only from that
	position onward.  Blocks upstream of the dirty position reuse their
	cached stage results and output signals.

	Cache is stored in st.session_state[_PIPELINE_RESULT_CACHE_KEY] as a
	list of per-block dicts:
	  - block_type, instance_id   — identity key for structural comparison
	  - controls_snapshot          — dict of session_state values for this block
	  - output_signal              — np.ndarray output of this block
	  - context_after              — shallow copy of the shared context dict after
	                                 this block ran (numpy arrays referenced, not copied)
	  - stage_result               — the rendered stage dict (None for bit_source)
	"""
	cache: list[dict] = st.session_state.get(_PIPELINE_RESULT_CACHE_KEY, [])
	dirty_from = _find_first_dirty_position(chain, cache)

	# Fast path: nothing has changed.
	if dirty_from >= len(chain):
		return [e["stage_result"] for e in cache[: len(chain)] if e["stage_result"] is not None]

	# Keep the valid prefix of the cache.
	new_cache: list[dict] = list(cache[:dirty_from])
	stage_results: list[dict] = [e["stage_result"] for e in new_cache if e["stage_result"] is not None]

	# Restore the signal and context from the last clean cache entry.
	if dirty_from == 0:
		context: dict = {}
		signal = np.array([], dtype=np.complex128)
	else:
		prev = new_cache[-1]
		# Shallow copy so that downstream blocks can add keys without corrupting the cache.
		context = dict(prev["context_after"])
		signal = prev["output_signal"]

	# Recompute every block from dirty_from onward.
	for block in chain[dirty_from:]:
		result = block.process(signal, context)
		signal = result.output_signal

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
				block.display_name,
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
			"controls_snapshot": _snapshot_block_controls(block.instance_id),
			"output_signal": signal,
			"context_after": dict(context),  # shallow copy — arrays referenced, not copied
			"stage_result": stage_result,
		})

	st.session_state[_PIPELINE_RESULT_CACHE_KEY] = new_cache
	return stage_results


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
	initialize_control_state()

	cm = ChainManager()
	chain = cm.get_chain()
	stage_results = _execute_pipeline(chain)

	render_bank()
	render_chain()
	render_visualizations(stage_results)
	render_metrics(stage_results)

	if stage_results:
		render_information_chain(_build_info_chain_summary(chain, stage_results, cm))

	render_controls()
