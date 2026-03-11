from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class PANonlinearitySimpleBlock(ProcessingBlock):
    """Applies soft saturation PA nonlinearity via tanh model.

    compression = 10^(pa_1dbcp_dbm / 20)
    out_real = compression * tanh(in_real / compression)
    out_imag = compression * tanh(in_imag / compression)
    """

    block_type: str = "pa_nonlinearity_simple"
    display_name: str = "PA Nonlinearity (Simple)"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"pa_1dbcp_dbm": 0}

    # ------------------------------------------------------------------
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        key = f"{self.instance_id}_pa_1dbcp_dbm"
        p1dbcp_dbm = float(st.session_state.get(key, self.controls.get("pa_1dbcp_dbm", 0)))

        compression = 10.0 ** (p1dbcp_dbm / 20.0)
        if compression <= 0:
            compression = 1e-9
        soft_real = compression * np.tanh(input_signal.real / compression)
        soft_imag = compression * np.tanh(input_signal.imag / compression)
        output = (soft_real + 1j * soft_imag).astype(np.complex128)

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
        key = f"{self.instance_id}_pa_1dbcp_dbm"
        if key not in st.session_state:
            st.session_state[key] = self.controls.get("pa_1dbcp_dbm", 0)
        st.slider(
            "PA 1dB Compression Point (dBm)",
            min_value=-10,
            max_value=10,
            step=1,
            key=key,
        )


BLOCK_REGISTRY["pa_nonlinearity_simple"] = PANonlinearitySimpleBlock
