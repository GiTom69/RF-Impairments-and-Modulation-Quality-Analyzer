from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class IQGainMismatchBlock(ProcessingBlock):
    """Applies I-channel gain mismatch: I' = I * 10^(gain_db/20)."""

    block_type: str = "iq_gain_mismatch"
    display_name: str = "IQ Gain Mismatch"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"gain_mismatch_db": 0}

    # ------------------------------------------------------------------
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        key = f"{self.instance_id}_gain_mismatch_db"
        gain_db = float(st.session_state.get(key, self.controls.get("gain_mismatch_db", 0)))

        gain_lin = 10.0 ** (gain_db / 20.0)
        i_out = input_signal.real * gain_lin
        q_out = input_signal.imag
        output = (i_out + 1j * q_out).astype(np.complex128)

        return BlockResult(
            output_signal=output,
            symbols=context.get("symbols", np.array([], dtype=np.complex128)),
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=context.get("freqs", np.array([], dtype=np.float64)),
            psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
            metrics={},
        )

    # ------------------------------------------------------------------
    def render_controls(self) -> None:
        key = f"{self.instance_id}_gain_mismatch_db"
        if key not in st.session_state:
            st.session_state[key] = self.controls.get("gain_mismatch_db", 0)
        st.slider(
            "Gain Mismatch (dB)",
            min_value=-10,
            max_value=10,
            step=1,
            key=key,
        )


BLOCK_REGISTRY["iq_gain_mismatch"] = IQGainMismatchBlock
