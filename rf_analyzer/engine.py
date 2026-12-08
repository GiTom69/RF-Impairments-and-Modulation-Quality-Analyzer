from __future__ import annotations

from collections import Counter
import importlib
import sys
import time
import uuid
import zlib
from typing import Any

import numpy as np

from rf_analyzer.blocks.base import ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY
from rf_analyzer.utils.fft_utils import compute_obw_bounds, compute_power_spectrum

_FIXED_ANCHORS_FRONT = ["bit_source", "iq_modulator"]
_FIXED_ANCHORS_BACK = ["channel_awgn", "adc_quantizer"]
_FIXED_BLOCK_TYPES = frozenset(_FIXED_ANCHORS_FRONT + _FIXED_ANCHORS_BACK)

_BLOCK_MODULES = [
    "rf_analyzer.blocks.fixed.bit_source",
    "rf_analyzer.blocks.fixed.iq_modulator",
    "rf_analyzer.blocks.fixed.channel_awgn",
    "rf_analyzer.blocks.fixed.adc_quantizer",
    "rf_analyzer.blocks.pulse_shaping.pulse_shape",
    "rf_analyzer.blocks.pulse_shaping.matched_filter",
    "rf_analyzer.blocks.impairments.iq_gain_mismatch",
    "rf_analyzer.blocks.impairments.iq_phase_mismatch",
    "rf_analyzer.blocks.impairments.phase_noise_simple",
    "rf_analyzer.blocks.impairments.phase_noise_advanced",
    "rf_analyzer.blocks.impairments.pa_nonlinearity_simple",
    "rf_analyzer.blocks.impairments.pa_nonlinearity_advanced",
    "rf_analyzer.blocks.impairments.noise_figure",
]

# Declarative UI control schemas so any frontend can render controls dynamically.
CONTROL_SCHEMAS: dict[str, list[dict[str, Any]]] = {
    "bit_source": [
        {
            "name": "source_type",
            "label": "Source Type",
            "type": "select",
            "options": ["Random", "File", "binary string"],
            "default": "Random",
        },
        {
            "name": "source_input",
            "label": "Seed / Pattern / Path",
            "type": "text",
            "default": "12345",
        },
    ],
    "iq_modulator": [
        {
            "name": "modulation_type",
            "label": "Modulation",
            "type": "select",
            "options": ["BPSK", "QPSK", "16-QAM", "64-QAM"],
            "default": "16-QAM",
        },
        {
            "name": "samples_per_symbol",
            "label": "Samples / Symbol",
            "type": "slider",
            "min": 1,
            "max": 64,
            "step": 1,
            "default": 8,
            "unit": "sps",
        },
    ],
    "pulse_shape": [
        {
            "name": "filter_type",
            "label": "Filter Type",
            "type": "select",
            "options": ["Root Raised Cosine", "Raised Cosine", "Gaussian", "Sinc", "Rectangular"],
            "default": "Root Raised Cosine",
        },
        {
            "name": "rolloff",
            "label": "Roll-off / BT",
            "type": "slider",
            "min": 0.1,
            "max": 0.9,
            "step": 0.05,
            "default": 0.35,
            "visible_when": {"filter_type": ["Root Raised Cosine", "Raised Cosine", "Gaussian"]},
        },
        {
            "name": "span_symbols",
            "label": "Filter Span",
            "type": "slider",
            "min": 4,
            "max": 16,
            "step": 2,
            "default": 8,
            "unit": "sym",
        },
    ],
    "matched_filter": [
        {
            "name": "filter_type",
            "label": "Filter Type",
            "type": "select",
            "options": ["Root Raised Cosine", "Raised Cosine", "Gaussian", "Sinc", "Rectangular"],
            "default": "Root Raised Cosine",
        },
        {
            "name": "rolloff",
            "label": "Roll-off / BT",
            "type": "slider",
            "min": 0.1,
            "max": 0.9,
            "step": 0.05,
            "default": 0.35,
            "visible_when": {"filter_type": ["Root Raised Cosine", "Raised Cosine", "Gaussian"]},
        },
        {
            "name": "span_symbols",
            "label": "Filter Span",
            "type": "slider",
            "min": 4,
            "max": 16,
            "step": 2,
            "default": 8,
            "unit": "sym",
        },
    ],
    "phase_noise_advanced": [
        {"name": "pn_10hz", "label": "10 Hz", "type": "slider", "min": -150.0, "max": 0.0, "step": 1.0, "default": -30.0, "unit": "dBc/Hz"},
        {"name": "pn_100hz", "label": "100 Hz", "type": "slider", "min": -150.0, "max": 0.0, "step": 1.0, "default": -40.0, "unit": "dBc/Hz"},
        {"name": "pn_1khz", "label": "1 kHz", "type": "slider", "min": -150.0, "max": 0.0, "step": 1.0, "default": -60.0, "unit": "dBc/Hz"},
        {"name": "pn_10khz", "label": "10 kHz", "type": "slider", "min": -150.0, "max": 0.0, "step": 1.0, "default": -80.0, "unit": "dBc/Hz"},
        {"name": "pn_100khz", "label": "100 kHz", "type": "slider", "min": -150.0, "max": 0.0, "step": 1.0, "default": -100.0, "unit": "dBc/Hz"},
        {"name": "pn_1mhz", "label": "1 MHz", "type": "slider", "min": -150.0, "max": 0.0, "step": 1.0, "default": -120.0, "unit": "dBc/Hz"},
        {"name": "seed", "label": "RNG Seed", "type": "number", "min": 0, "max": 2147483647, "step": 1, "default": 1234},
    ],
    "pa_nonlinearity_advanced": [
        {
            "name": "model",
            "label": "AM-AM Model",
            "type": "select",
            "options": [
                "Ideal Linear",
                "Hard Limiter",
                "Polynomial Nonlinear",
                "Gain Compression",
                "Rapp",
                "Soft Saturation (Tanh)",
            ],
            "default": "Rapp",
        },
        {
            "name": "gain_db",
            "label": "Small-Signal Gain",
            "type": "slider",
            "min": -10.0,
            "max": 12.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "dB",
        },
        {
            "name": "sat_level",
            "label": "Saturation / Clip Level",
            "type": "slider",
            "min": 0.2,
            "max": 3.0,
            "step": 0.05,
            "default": 1.2,
            "unit": "V",
            "visible_when": {"model": ["Hard Limiter", "Rapp", "Soft Saturation (Tanh)"]},
        },
        {
            "name": "smoothness_p",
            "label": "Smoothness (p)",
            "type": "slider",
            "min": 0.5,
            "max": 10.0,
            "step": 0.25,
            "default": 2.0,
            "visible_when": {"model": ["Rapp"]},
        },
        {
            "name": "ip3_db",
            "label": "IIP3",
            "type": "slider",
            "min": 0.0,
            "max": 25.0,
            "step": 0.5,
            "default": 10.0,
            "unit": "dBr",
            "visible_when": {"model": ["Polynomial Nonlinear"]},
        },
        {
            "name": "p1db_db",
            "label": "P1dB Compression",
            "type": "slider",
            "min": -10.0,
            "max": 15.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "dBr",
            "visible_when": {"model": ["Gain Compression"]},
        },
    ],
    "noise_figure": [
        {
            "name": "nf_db",
            "label": "Noise Figure (NF)",
            "type": "slider",
            "min": 0.0,
            "max": 10.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "dB",
        },
        {
            "name": "noise_floor_db",
            "label": "Input Thermal Floor",
            "type": "slider",
            "min": -50.0,
            "max": -10.0,
            "step": 1.0,
            "default": -28.0,
            "unit": "dB",
        },
        {
            "name": "seed",
            "label": "RNG Seed",
            "type": "number",
            "min": 0,
            "max": 2147483647,
            "step": 1,
            "default": 1234,
        },
    ],
    "rrc_filter": [
        {
            "name": "rolloff",
            "label": "Rolloff (alpha)",
            "type": "slider",
            "min": 0.1,
            "max": 1.0,
            "step": 0.05,
            "default": 0.35,
        },
        {
            "name": "span_symbols",
            "label": "Filter Span",
            "type": "slider",
            "min": 4,
            "max": 16,
            "step": 2,
            "default": 8,
            "unit": "sym",
        },
    ],
    "iq_gain_mismatch": [
        {
            "name": "gain_mismatch_db",
            "label": "Gain Mismatch",
            "type": "slider",
            "min": -10.0,
            "max": 10.0,
            "step": 0.1,
            "default": 0.0,
            "unit": "dB",
        },
    ],
    "iq_phase_mismatch": [
        {
            "name": "phase_mismatch_deg",
            "label": "Phase Mismatch",
            "type": "slider",
            "min": -45.0,
            "max": 45.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "deg",
        },
    ],
    "phase_noise_simple": [
        {
            "name": "model",
            "label": "Model",
            "type": "select",
            "options": ["Wiener (1/f^2)", "White"],
            "default": "Wiener (1/f^2)",
        },
        {
            "name": "phase_noise_deg",
            "label": "Phase Noise RMS",
            "type": "slider",
            "min": 0.0,
            "max": 45.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "deg",
        },
        {
            "name": "seed",
            "label": "RNG Seed",
            "type": "number",
            "min": 0,
            "max": 2147483647,
            "step": 1,
            "default": 1234,
        },
    ],
    "pa_nonlinearity_simple": [
        {
            "name": "pa_1dbcp_dbm",
            "label": "1 dB Compression",
            "type": "slider",
            "min": -10.0,
            "max": 20.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "dBr",
        },
        {
            "name": "am_pm_deg",
            "label": "AM-PM Shift",
            "type": "slider",
            "min": 0.0,
            "max": 30.0,
            "step": 0.5,
            "default": 0.0,
            "unit": "deg",
        },
    ],
    "channel_awgn": [
        {
            "name": "snr_db",
            "label": "Channel SNR (Es/N0)",
            "type": "slider",
            "min": -10.0,
            "max": 40.0,
            "step": 0.5,
            "default": 20.0,
            "unit": "dB",
        },
    ],
    "adc_quantizer": [
        {
            "name": "adc_bits",
            "label": "Resolution",
            "type": "slider",
            "min": 4,
            "max": 16,
            "step": 1,
            "default": 12,
            "unit": "bits",
        },
        {
            "name": "full_scale",
            "label": "Full-Scale (+/-)",
            "type": "slider",
            "min": 0.5,
            "max": 5.0,
            "step": 0.1,
            "default": 2.0,
            "unit": "V",
        },
    ],
}


def ensure_blocks_imported() -> None:
    for mod_name in _BLOCK_MODULES:
        if mod_name not in sys.modules:
            importlib.import_module(mod_name)


def _gray_code(value: int) -> int:
    return value ^ (value >> 1)


def _bits_per_symbol(modulation_type: str) -> int:
    return {"BPSK": 1, "QPSK": 2, "16-QAM": 4, "64-QAM": 6}[modulation_type]


def demodulate_bits(rx_symbols: np.ndarray, modulation_type: str) -> np.ndarray:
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
    gray_order = np.array([_gray_code(i) for i in range(2**bits_per_axis)], dtype=np.int64)
    thresholds = (levels[:-1] + levels[1:]) / 2.0
    m_order = 1 << bps
    scale = np.sqrt(2.0 * (m_order - 1) / 3.0)
    indices_i = np.digitize(rx_symbols.real * scale, thresholds)
    indices_q = np.digitize(rx_symbols.imag * scale, thresholds)
    binary_i = gray_order[indices_i]
    binary_q = gray_order[indices_q]
    shifts = np.arange(bits_per_axis - 1, -1, -1, dtype=np.int64)
    bits_i = ((binary_i[:, None] >> shifts) & 1).astype(np.uint8)
    bits_q = ((binary_q[:, None] >> shifts) & 1).astype(np.uint8)
    return np.hstack((bits_i, bits_q)).reshape(-1).astype(np.uint8)


def compute_acpr_db(psd: np.ndarray, freqs: np.ndarray, symbol_rate_hz: float = 1e6) -> float:
    if len(psd) < 8 or len(freqs) != len(psd) or symbol_rate_hz <= 0:
        return 0.0
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd, dtype=np.float64)
    half_bw = 0.5 * float(symbol_rate_hz)
    main = float(np.sum(p[np.abs(f) <= half_bw]))
    if main <= 0.0:
        return 0.0
    left = float(np.sum(p[(f >= -3.0 * half_bw) & (f < -half_bw)]))
    right = float(np.sum(p[(f > half_bw) & (f <= 3.0 * half_bw)]))
    adj = max(left, right)
    if adj <= 0.0:
        return -120.0
    return float(10.0 * np.log10((adj + 1e-18) / (main + 1e-18)))


def compute_stage_metrics(
    reference_symbols: np.ndarray,
    stage_symbols: np.ndarray,
    reference_bits: np.ndarray,
    modulation_type: str,
    spectrum_signal: np.ndarray | None = None,
    sampling_rate_hz: float = 1e6,
    symbol_rate_hz: float = 1e6,
) -> dict[str, Any]:
    stage_bits = demodulate_bits(stage_symbols, modulation_type)
    n_bits = min(len(stage_bits), len(reference_bits))
    bit_errors = int(np.sum(stage_bits[:n_bits] != reference_bits[:n_bits]))
    ber = bit_errors / n_bits if n_bits else 0.0

    fft_signal = stage_symbols if spectrum_signal is None else spectrum_signal
    freqs, psd = compute_power_spectrum(fft_signal, sampling_rate=sampling_rate_hz)

    n = min(len(stage_symbols), len(reference_symbols))
    if n > 0:
        err = stage_symbols[:n] - reference_symbols[:n]
        ref_pwr = float(np.mean(np.abs(reference_symbols[:n]) ** 2))
        err_pwr = float(np.mean(np.abs(err) ** 2))
        evm_percent = float(np.sqrt(err_pwr / ref_pwr) * 100.0) if ref_pwr > 0.0 else 0.0
        mer_db = float(np.inf) if (ref_pwr > 0.0 and err_pwr <= 1e-30) else (
            float(10.0 * np.log10(ref_pwr / err_pwr)) if ref_pwr > 0.0 else 0.0
        )
    else:
        evm_percent = 0.0
        mer_db = 0.0

    evm_ratio = max(evm_percent / 100.0, 1e-12)
    acpr_db = compute_acpr_db(psd, freqs, symbol_rate_hz=symbol_rate_hz)
    obw_hz, obw_lower_hz, obw_upper_hz = compute_obw_bounds(freqs, psd)

    return {
        "freqs": freqs,
        "psd_db": 10.0 * np.log10(psd + 1e-18),
        "acpr_db": acpr_db,
        "obw_hz": obw_hz,
        "obw_bounds_hz": [obw_lower_hz, obw_upper_hz],
        "symbol_rate_hz": symbol_rate_hz,
        "metrics": {
            "evm_percent": evm_percent,
            "evm_db": float(20.0 * np.log10(evm_ratio)),
            "ber": ber,
            "snr_db": mer_db,
            "mer_db": mer_db,
        },
    }


def get_registry_metadata() -> list[dict[str, Any]]:
    ensure_blocks_imported()
    items: list[dict[str, Any]] = []
    for block_type, cls in BLOCK_REGISTRY.items():
        items.append({
            "block_type": block_type,
            "display_name": cls.display_name,
            "bank_category": cls.bank_category,
            "is_fixed": block_type in _FIXED_BLOCK_TYPES,
            "controls": CONTROL_SCHEMAS.get(block_type, []),
        })
    return items


class PipelineEngine:
    """Framework-agnostic RF signal chain manager with prefix-based caching."""

    def __init__(self) -> None:
        ensure_blocks_imported()
        self._fixed_front: list[dict[str, Any]] = [
            self._create_entry(bt, default_viz=(bt != "bit_source"))
            for bt in _FIXED_ANCHORS_FRONT
        ]
        self._configurable: list[dict[str, Any]] = []
        self._fixed_back: list[dict[str, Any]] = [
            self._create_entry(bt, default_viz=True)
            for bt in _FIXED_ANCHORS_BACK
        ]
        self.selected_block_id: str | None = self._fixed_front[1]["instance_id"]
        self._cache: list[dict[str, Any]] = []

    def _create_entry(self, block_type: str, default_viz: bool = False) -> dict[str, Any]:
        cls = BLOCK_REGISTRY.get(block_type)
        if cls is None:
            raise ValueError(f"Unknown block type: {block_type!r}")
        instance_id = str(uuid.uuid4())
        seed = zlib.crc32(instance_id.encode("utf-8")) & 0x7FFFFFFF
        block = cls(instance_id=instance_id, seed=seed)
        params = dict(block.controls)
        if "seed" in params:
            params["seed"] = seed
        return {
            "block_type": block_type,
            "instance_id": instance_id,
            "seed": seed,
            "display_name": cls.display_name,
            "bank_category": cls.bank_category,
            "is_fixed": block_type in _FIXED_BLOCK_TYPES,
            "params": params,
            "viz": {
                "spectrum": default_viz and block_type != "bit_source",
                "constellation": default_viz and block_type != "bit_source",
                "metrics": default_viz and block_type != "bit_source",
            },
        }

    def all_entries(self) -> list[dict[str, Any]]:
        return self._fixed_front + self._configurable + self._fixed_back

    def add_block(self, block_type: str, position: int | None = None) -> str:
        if block_type in _FIXED_BLOCK_TYPES:
            raise ValueError(f"Cannot add fixed block type {block_type!r}")
        entry = self._create_entry(block_type, default_viz=True)
        if position is None:
            self._configurable.append(entry)
        else:
            idx = max(0, min(int(position), len(self._configurable)))
            self._configurable.insert(idx, entry)
        self.selected_block_id = entry["instance_id"]
        return entry["instance_id"]

    def remove_block(self, instance_id: str) -> None:
        if any(e["instance_id"] == instance_id for e in self._fixed_front + self._fixed_back):
            raise ValueError("Cannot remove fixed anchor blocks")
        self._configurable = [e for e in self._configurable if e["instance_id"] != instance_id]
        if self.selected_block_id == instance_id:
            self.selected_block_id = self._fixed_front[1]["instance_id"]

    def move_block(self, instance_id: str, direction: str) -> None:
        idx = next((i for i, e in enumerate(self._configurable) if e["instance_id"] == instance_id), None)
        if idx is None:
            return
        if direction == "up" and idx > 0:
            self._configurable[idx], self._configurable[idx - 1] = self._configurable[idx - 1], self._configurable[idx]
        elif direction == "down" and idx < len(self._configurable) - 1:
            self._configurable[idx], self._configurable[idx + 1] = self._configurable[idx + 1], self._configurable[idx]

    def reorder_block(self, instance_id: str, target_index: int) -> None:
        idx = next((i for i, e in enumerate(self._configurable) if e["instance_id"] == instance_id), None)
        if idx is None:
            return
        item = self._configurable.pop(idx)
        clamped = max(0, min(int(target_index), len(self._configurable)))
        self._configurable.insert(clamped, item)

    def set_param(self, instance_id: str, name: str, value: Any) -> None:
        for entry in self.all_entries():
            if entry["instance_id"] == instance_id:
                entry["params"][name] = value
                return
        raise ValueError(f"Unknown instance_id: {instance_id!r}")

    def set_viz(self, instance_id: str, viz_type: str, enabled: bool) -> None:
        for entry in self.all_entries():
            if entry["instance_id"] == instance_id:
                if entry["block_type"] == "bit_source":
                    return
                if viz_type in entry["viz"]:
                    entry["viz"][viz_type] = bool(enabled)
                return

    def _disambiguate_labels(self, entries: list[dict[str, Any]]) -> dict[str, str]:
        counts = Counter(e["block_type"] for e in entries)
        seen: dict[str, int] = {}
        labels: dict[str, str] = {}
        for e in entries:
            if counts[e["block_type"]] > 1:
                seen[e["block_type"]] = seen.get(e["block_type"], 0) + 1
                labels[e["instance_id"]] = f"{e['display_name']} #{seen[e['block_type']]}"
            else:
                labels[e["instance_id"]] = e["display_name"]
        return labels

    def _find_dirty_index(self, entries: list[dict[str, Any]]) -> int:
        limit = min(len(entries), len(self._cache))
        for i in range(limit):
            e = entries[i]
            c = self._cache[i]
            if c["instance_id"] != e["instance_id"] or c["block_type"] != e["block_type"]:
                return i
            if c["params_snapshot"] != e["params"]:
                return i
        if len(entries) > len(self._cache):
            return len(self._cache)
        return len(entries)

    def _build_selected_preview(self, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
        sel = next((e for e in entries if e["instance_id"] == self.selected_block_id), None)
        if sel is None:
            return None
        bt = sel["block_type"]
        params = sel["params"]
        if bt == "phase_noise_advanced":
            from rf_analyzer.blocks.impairments.phase_noise_advanced import DECADES_HZ
            labels = ["10Hz", "100Hz", "1kHz", "10kHz", "100kHz", "1MHz"]
            return {
                "kind": "ssb_profile",
                "decades": [
                    {
                        "key": key,
                        "label": lbl,
                        "freq_hz": freq_hz,
                        "db": float(params.get(key, default_db)),
                    }
                    for (key, freq_hz, default_db), lbl in zip(DECADES_HZ, labels)
                ],
            }
        if bt == "pa_nonlinearity_advanced":
            from rf_analyzer.blocks.impairments.pa_nonlinearity_advanced import evaluate_am_am
            pin_db = np.linspace(-20.0, 12.0, 49)
            r_in = 10.0 ** (pin_db / 20.0)
            r_out = evaluate_am_am(
                r_in,
                model=str(params.get("model", "Rapp")),
                gain_db=float(params.get("gain_db", 0.0)),
                sat_level=float(params.get("sat_level", 1.2)),
                smoothness_p=float(params.get("smoothness_p", 2.0)),
                ip3_db=float(params.get("ip3_db", 10.0)),
                p1db_db=float(params.get("p1db_db", 0.0)),
            )
            pout_db = 20.0 * np.log10(np.maximum(r_out, 1e-6))
            linear_db = pin_db + float(params.get("gain_db", 0.0))
            return {
                "kind": "am_am",
                "pin_db": np.round(pin_db, 2).tolist(),
                "pout_db": np.round(pout_db, 2).tolist(),
                "linear_db": np.round(linear_db, 2).tolist(),
            }
        if bt in ("pulse_shape", "matched_filter"):
            from rf_analyzer.blocks.pulse_shaping.pulse_shape import design_pulse_taps
            iq_entry = next((e for e in entries if e["block_type"] == "iq_modulator"), None)
            sps = max(int(iq_entry["params"].get("samples_per_symbol", 8)) if iq_entry else 8, 2)
            t_sym, taps = design_pulse_taps(
                filter_type=str(params.get("filter_type", "Root Raised Cosine")),
                sps=min(sps, 16),
                rolloff=float(params.get("rolloff", 0.35)),
                span_symbols=int(params.get("span_symbols", 8)),
            )
            return {
                "kind": "impulse",
                "t_sym": np.round(t_sym, 3).tolist(),
                "taps": np.round(taps, 4).tolist(),
            }
        return None

    def run(self) -> dict[str, Any]:
        """Execute pipeline with prefix caching and return JSON-serializable state + stages."""
        t0 = time.perf_counter()
        entries = self.all_entries()
        labels = self._disambiguate_labels(entries)
        dirty_from = self._find_dirty_index(entries)

        if dirty_from >= len(entries):
            self._cache = self._cache[: len(entries)]
            warnings = list(self._cache[-1]["context_after"].get("warnings", [])) if self._cache else []
            errors: list[str] = []
        else:
            new_cache = list(self._cache[:dirty_from])
            if dirty_from == 0:
                context: dict[str, Any] = {}
                signal = np.array([], dtype=np.complex128)
            else:
                prev = new_cache[-1]
                context = dict(prev["context_after"])
                if "warnings" in context:
                    context["warnings"] = list(context["warnings"])
                signal = prev["output_signal"]

            errors = []
            for entry in entries[dirty_from:]:
                cls = BLOCK_REGISTRY[entry["block_type"]]
                block: ProcessingBlock = cls(instance_id=entry["instance_id"], seed=entry["seed"])
                block.controls = dict(entry["params"])
                try:
                    result = block.process(signal, context)
                    signal = result.output_signal
                except Exception as exc:
                    errors.append(f"Block '{labels[entry['instance_id']]}' failed: {exc}")
                    break

                stage_data = None
                if entry["block_type"] != "bit_source":
                    ideal_symbols = context.get("ideal_symbols", np.array([], dtype=np.complex128))
                    padded_bits = context.get("padded_bits", np.array([], dtype=np.uint8))
                    modulation_type = context.get("modulation_type", "BPSK")
                    sampling_rate_hz = float(context.get("sampling_rate_hz", 1e6))
                    symbol_rate_hz = float(context.get("symbol_rate_hz", 1e6))
                    stage_symbols = (
                        ideal_symbols.copy()
                        if signal.size == 0
                        else extract_symbols(signal, context)
                    )
                    spectrum_signal = signal if signal.size else stage_symbols
                    m = compute_stage_metrics(
                        ideal_symbols,
                        stage_symbols,
                        padded_bits,
                        modulation_type,
                        spectrum_signal=spectrum_signal,
                        sampling_rate_hz=sampling_rate_hz,
                        symbol_rate_hz=symbol_rate_hz,
                    )
                    unique_ideal = (
                        np.unique(np.round(ideal_symbols, 6))
                        if ideal_symbols.size
                        else np.array([], dtype=np.complex128)
                    )
                    stage_data = {
                        "instance_id": entry["instance_id"],
                        "block_type": entry["block_type"],
                        "freqs": np.round(m["freqs"], 2).tolist(),
                        "psd_db": np.round(m["psd_db"], 3).tolist(),
                        "sym_i": np.round(stage_symbols.real, 5).tolist(),
                        "sym_q": np.round(stage_symbols.imag, 5).tolist(),
                        "ideal_i": np.round(unique_ideal.real, 5).tolist(),
                        "ideal_q": np.round(unique_ideal.imag, 5).tolist(),
                        "acpr_db": m["acpr_db"],
                        "obw_hz": m["obw_hz"],
                        "obw_bounds_hz": m["obw_bounds_hz"],
                        "metrics": {
                            "evm_percent": m["metrics"]["evm_percent"],
                            "evm_db": m["metrics"]["evm_db"],
                            "ber": m["metrics"]["ber"],
                            "mer_db": None if np.isinf(m["metrics"]["mer_db"]) else m["metrics"]["mer_db"],
                            "mer_is_inf": bool(np.isinf(m["metrics"]["mer_db"])),
                        },
                    }

                new_cache.append({
                    "instance_id": entry["instance_id"],
                    "block_type": entry["block_type"],
                    "params_snapshot": dict(entry["params"]),
                    "output_signal": signal,
                    "context_after": dict(context),
                    "stage_data": stage_data,
                })

            self._cache = new_cache
            warnings = list(context.get("warnings", []))

        stages: list[dict[str, Any]] = []
        entry_by_id = {e["instance_id"]: e for e in entries}
        for c in self._cache:
            if c["stage_data"] is None:
                continue
            e = entry_by_id.get(c["instance_id"])
            if e is None:
                continue
            viz = e["viz"]
            stage_out = {
                "instance_id": c["instance_id"],
                "name": labels[c["instance_id"]],
                "viz": dict(viz),
                "acpr_db": c["stage_data"]["acpr_db"],
                "obw_hz": c["stage_data"]["obw_hz"],
                "obw_bounds_hz": c["stage_data"]["obw_bounds_hz"],
                "metrics": c["stage_data"]["metrics"],
            }
            # Only serialize heavy plot arrays for stages whose plots are actually enabled!
            if viz["spectrum"]:
                stage_out["freqs"] = c["stage_data"]["freqs"]
                stage_out["psd_db"] = c["stage_data"]["psd_db"]
            if viz["constellation"]:
                stage_out["sym_i"] = c["stage_data"]["sym_i"]
                stage_out["sym_q"] = c["stage_data"]["sym_q"]
                stage_out["ideal_i"] = c["stage_data"]["ideal_i"]
                stage_out["ideal_q"] = c["stage_data"]["ideal_q"]
            stages.append(stage_out)

        compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        chain_payload = [
            {
                "instance_id": e["instance_id"],
                "block_type": e["block_type"],
                "display_name": labels[e["instance_id"]],
                "bank_category": e["bank_category"],
                "is_fixed": e["is_fixed"],
                "params": dict(e["params"]),
                "viz": dict(e["viz"]),
            }
            for e in entries
        ]

        return {
            "type": "pipeline_state",
            "compute_ms": compute_ms,
            "selected_block_id": self.selected_block_id,
            "selected_preview": self._build_selected_preview(entries),
            "chain": chain_payload,
            "stages": stages,
            "warnings": warnings,
            "errors": errors,
        }
