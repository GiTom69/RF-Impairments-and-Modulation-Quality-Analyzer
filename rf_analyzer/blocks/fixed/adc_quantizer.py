from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


def _calculate_enob(sr: float, n_bits: int) -> float:
    return n_bits - np.log2(sr / (sr / 2))


def _quantize(sample: float, sr: float, n_bits: int) -> float:
    clipped = np.clip(sample, -1.0, 1.0)
    q_step = 2.0 ** (1 - _calculate_enob(sr, n_bits))
    return float(np.round(clipped / q_step) * q_step)


class ADCQuantizerBlock(ProcessingBlock):
    """Quantizes the complex signal to a fixed number of ADC bits."""

    block_type: str = "adc_quantizer"
    display_name: str = "ADC Quantizer"
    bank_category: str = "fixed"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"adc_bits": 12}

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        bits_key = f"{self.instance_id}_adc_bits"
        adc_bits = int(st.session_state.get(bits_key, self.controls.get("adc_bits", 12)))
        sampling_rate_hz = float(context.get("sampling_rate_hz", 1e6))

        real_q = np.array([_quantize(float(v), sampling_rate_hz, adc_bits) for v in input_signal.real])
        imag_q = np.array([_quantize(float(v), sampling_rate_hz, adc_bits) for v in input_signal.imag])
        output = (real_q + 1j * imag_q).astype(np.complex128)

        return BlockResult(
            output_signal=output,
            symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=np.array([], dtype=np.float64),
            psd_db=np.array([], dtype=np.float64),
            metrics={},
        )

    def render_controls(self) -> None:
        bits_key = f"{self.instance_id}_adc_bits"
        if bits_key not in st.session_state:
            st.session_state[bits_key] = self.controls.get("adc_bits", 12)
        st.slider("Number of bits", min_value=4, max_value=32, step=1, key=bits_key)


BLOCK_REGISTRY["adc_quantizer"] = ADCQuantizerBlock
