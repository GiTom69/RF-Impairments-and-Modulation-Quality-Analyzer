from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class IQPhaseMismatchBlock(ProcessingBlock):
    """Applies IQ phase mismatch: Q' = Q*cos(phi) + I*sin(phi), I unchanged."""

    block_type: str = "iq_phase_mismatch"
    display_name: str = "IQ Phase Mismatch"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"phase_mismatch_deg": 0.0}

    # ------------------------------------------------------------------
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        phase_deg = float(self.get_param("phase_mismatch_deg", 0.0))

        phi = np.deg2rad(phase_deg)
        i_out = input_signal.real
        q_out = input_signal.imag * np.cos(phi) + input_signal.real * np.sin(phi)
        output = (i_out + 1j * q_out).astype(np.complex128)

        return BlockResult(
            output_signal=output,
            symbols=extract_symbols(output, context),
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=context.get("freqs", np.array([], dtype=np.float64)),
            psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
            metrics={},
        )

    # ------------------------------------------------------------------
    def render_controls(self) -> None:
        key = f"{self.instance_id}_phase_mismatch_deg"
        if key not in st.session_state:
            st.session_state[key] = float(self.controls.get("phase_mismatch_deg", 0.0))
        st.slider(
            "Phase Mismatch (deg)",
            min_value=-45.0,
            max_value=45.0,
            step=0.5,
            key=key,
        )


BLOCK_REGISTRY["iq_phase_mismatch"] = IQPhaseMismatchBlock
