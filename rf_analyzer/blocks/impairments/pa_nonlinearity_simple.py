from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


_TANH_P1DB_FACTOR = 0.6124646942  # u where tanh(u)/u = 10^(-1/20)


class PANonlinearitySimpleBlock(ProcessingBlock):
    """Applies polar-envelope AM-AM / AM-PM PA nonlinearity via tanh + Saleh phase model.

    For y = A_sat * tanh(r / A_sat) * exp(j * (angle(x) + phi(r))),
    1 dB gain compression occurs at r = A_1dB = 0.6005609 * A_sat.
    """

    block_type: str = "pa_nonlinearity_simple"
    display_name: str = "PA Nonlinearity (Simple)"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"pa_1dbcp_dbm": 0.0, "am_pm_deg": 0.0}

    # ------------------------------------------------------------------
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        key = f"{self.instance_id}_pa_1dbcp_dbm"
        pm_key = f"{self.instance_id}_am_pm_deg"
        p1dbcp_db = float(st.session_state.get(key, self.controls.get("pa_1dbcp_dbm", 0.0)))
        am_pm_deg = float(st.session_state.get(pm_key, self.controls.get("am_pm_deg", 0.0)))

        a_1db = max(10.0 ** (p1dbcp_db / 20.0), 1e-9)
        a_sat = a_1db / _TANH_P1DB_FACTOR

        mag = np.abs(input_signal)
        safe_mag = np.where(mag > 1e-15, mag, 1.0)
        gain = np.where(mag > 1e-15, (a_sat * np.tanh(mag / a_sat)) / safe_mag, 1.0)
        output = input_signal * gain

        if am_pm_deg != 0.0:
            norm_pwr = (mag / a_sat) ** 2
            phase_shift = np.deg2rad(am_pm_deg) * (norm_pwr / (1.0 + norm_pwr))
            output = output * np.exp(1j * phase_shift)

        output = output.astype(np.complex128)
        sps = max(int(context.get("samples_per_symbol", 1)), 1)

        return BlockResult(
            output_signal=output,
            symbols=output[::sps],
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=context.get("freqs", np.array([], dtype=np.float64)),
            psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
            metrics={},
        )

    # ------------------------------------------------------------------
    def render_controls(self) -> None:
        key = f"{self.instance_id}_pa_1dbcp_dbm"
        pm_key = f"{self.instance_id}_am_pm_deg"
        if key not in st.session_state:
            st.session_state[key] = float(self.controls.get("pa_1dbcp_dbm", 0.0))
        if pm_key not in st.session_state:
            st.session_state[pm_key] = float(self.controls.get("am_pm_deg", 0.0))
        st.slider(
            "PA 1dB Compression Point (dBr)",
            min_value=-10.0,
            max_value=20.0,
            step=0.5,
            key=key,
        )
        st.slider(
            "PA AM-PM Shift (deg)",
            min_value=0.0,
            max_value=30.0,
            step=0.5,
            key=pm_key,
        )


BLOCK_REGISTRY["pa_nonlinearity_simple"] = PANonlinearitySimpleBlock
