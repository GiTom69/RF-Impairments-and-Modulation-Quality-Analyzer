from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


def _quantize_array(values: np.ndarray, n_bits: int, full_scale: float = 2.0) -> np.ndarray:
    """Vectorized bipolar uniform mid-tread quantization over [-full_scale, +full_scale]."""
    n_bits = max(int(n_bits), 1)
    full_scale = max(float(full_scale), 1e-9)
    q_step = (2.0 * full_scale) / (2.0 ** n_bits)
    clipped = np.clip(values, -full_scale, full_scale - q_step)
    return np.round(clipped / q_step) * q_step


class ADCQuantizerBlock(ProcessingBlock):
    """Quantizes the complex signal to a fixed number of ADC bits."""

    block_type: str = "adc_quantizer"
    display_name: str = "ADC Quantizer"
    bank_category: str = "fixed"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"adc_bits": 12, "full_scale": 2.0}

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        bits_key = f"{self.instance_id}_adc_bits"
        fs_key = f"{self.instance_id}_full_scale"
        adc_bits = int(st.session_state.get(bits_key, self.controls.get("adc_bits", 12)))
        full_scale = float(st.session_state.get(fs_key, self.controls.get("full_scale", 2.0)))

        real_q = _quantize_array(input_signal.real, adc_bits, full_scale=full_scale)
        imag_q = _quantize_array(input_signal.imag, adc_bits, full_scale=full_scale)
        output = (real_q + 1j * imag_q).astype(np.complex128)
        sps = max(int(context.get("samples_per_symbol", 1)), 1)

        return BlockResult(
            output_signal=output,
            symbols=output[::sps],
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=np.array([], dtype=np.float64),
            psd_db=np.array([], dtype=np.float64),
            metrics={},
        )

    def render_controls(self) -> None:
        bits_key = f"{self.instance_id}_adc_bits"
        fs_key = f"{self.instance_id}_full_scale"
        if bits_key not in st.session_state:
            st.session_state[bits_key] = int(self.controls.get("adc_bits", 12))
        if fs_key not in st.session_state:
            st.session_state[fs_key] = float(self.controls.get("full_scale", 2.0))
        st.slider("Number of bits", min_value=4, max_value=32, step=1, key=bits_key)
        st.slider("ADC Full-Scale (+/- V)", min_value=0.5, max_value=5.0, step=0.1, key=fs_key)


BLOCK_REGISTRY["adc_quantizer"] = ADCQuantizerBlock
