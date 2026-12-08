from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


def _gray_code(value: int) -> int:
    return value ^ (value >> 1)


def _inv_gray_code(value: int) -> int:
    """Convert Gray-coded integer back to natural binary index."""
    mask = value >> 1
    while mask:
        value ^= mask
        mask >>= 1
    return value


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
    pam_index = _inv_gray_code(binary)
    return float(2 * pam_index - max_level)


def _generate_symbols(bits: np.ndarray, modulation_type: str) -> tuple[np.ndarray, np.ndarray]:
    bits = np.asarray(bits, dtype=np.uint8)
    bps = _bits_per_symbol(modulation_type)
    if len(bits) == 0:
        return np.array([], dtype=np.complex128), bits
    padding = (-len(bits)) % bps
    if padding:
        bits = np.pad(bits, (0, padding), mode="constant")
    groups = bits.reshape(-1, bps)

    if modulation_type == "BPSK":
        symbols = (2.0 * groups[:, 0].astype(np.float64) - 1.0).astype(np.complex128)
        return symbols, bits

    if modulation_type == "QPSK":
        i = 2.0 * groups[:, 0].astype(np.float64) - 1.0
        q = 2.0 * groups[:, 1].astype(np.float64) - 1.0
        symbols = (i + 1j * q) / np.sqrt(2.0)
        return symbols.astype(np.complex128), bits

    bits_per_axis = bps // 2
    weights = (1 << np.arange(bits_per_axis - 1, -1, -1, dtype=np.int64))
    i_gray = groups[:, :bits_per_axis].astype(np.int64) @ weights
    q_gray = groups[:, bits_per_axis:].astype(np.int64) @ weights

    inv_lut = np.array([_inv_gray_code(v) for v in range(1 << bits_per_axis)], dtype=np.float64)
    max_level = float((1 << bits_per_axis) - 1)
    i_levels = 2.0 * inv_lut[i_gray] - max_level
    q_levels = 2.0 * inv_lut[q_gray] - max_level

    m_order = 1 << bps
    avg_energy = 2.0 * (m_order - 1) / 3.0
    return ((i_levels + 1j * q_levels) / np.sqrt(avg_energy)).astype(np.complex128), bits


class IQModulatorBlock(ProcessingBlock):
    """Generates IQ symbols from source bits and upsamples into a waveform."""

    block_type: str = "iq_modulator"
    display_name: str = "IQ Modulator"
    bank_category: str = "fixed"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"modulation_type": "16-QAM", "samples_per_symbol": 8}

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        modulation_type = str(self.get_param("modulation_type", "16-QAM"))
        samples_per_symbol = max(int(self.get_param("samples_per_symbol", 8)), 1)

        tx_bits = context.get("tx_bits", np.zeros(4096, dtype=np.uint8))
        tx_symbols, padded_bits = _generate_symbols(tx_bits, modulation_type)
        iq_waveform = np.repeat(tx_symbols.astype(np.complex128), samples_per_symbol)
        sampling_rate_hz = 1e6 * samples_per_symbol

        context["tx_symbols"] = tx_symbols
        context["padded_bits"] = padded_bits
        context["ideal_symbols"] = tx_symbols
        context["modulation_type"] = modulation_type
        context["samples_per_symbol"] = samples_per_symbol
        context["symbol_rate_hz"] = 1e6
        context["sampling_rate_hz"] = sampling_rate_hz
        context["tx_signal_power"] = float(np.mean(np.abs(iq_waveform) ** 2)) if iq_waveform.size else 1.0
        context.pop("rrc_taps", None)

        return BlockResult(
            output_signal=iq_waveform,
            symbols=tx_symbols,
            ideal_symbols=tx_symbols,
            freqs=np.array([], dtype=np.float64),
            psd_db=np.array([], dtype=np.float64),
            metrics={},
        )

    def render_controls(self) -> None:
        mod_key = f"{self.instance_id}_modulation_type"
        sps_key = f"{self.instance_id}_samples_per_symbol"
        if mod_key not in st.session_state:
            st.session_state[mod_key] = self.controls.get("modulation_type", "16-QAM")
        if sps_key not in st.session_state:
            st.session_state[sps_key] = self.controls.get("samples_per_symbol", 8)
        st.selectbox("Modulation Type", ["BPSK", "QPSK", "16-QAM", "64-QAM"], key=mod_key)
        st.slider("Samples per Symbol", min_value=1, max_value=64, step=1, key=sps_key)


BLOCK_REGISTRY["iq_modulator"] = IQModulatorBlock
