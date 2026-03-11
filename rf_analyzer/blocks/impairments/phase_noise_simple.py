from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class PhaseNoiseSimpleBlock(ProcessingBlock):
    """Applies simple phase noise: signal * exp(j * N(0, sigma^2)).

    The RNG is seeded per-instance for reproducibility.
    """

    block_type: str = "phase_noise_simple"
    display_name: str = "Phase Noise (Simple)"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"phase_noise_deg": 0, "seed": seed}

    # ------------------------------------------------------------------
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        deg_key = f"{self.instance_id}_phase_noise_deg"
        seed_key = f"{self.instance_id}_seed"

        phase_deg = float(st.session_state.get(deg_key, self.controls.get("phase_noise_deg", 0)))
        seed_val = int(st.session_state.get(seed_key, self.controls.get("seed", 1234)))

        if phase_deg <= 0:
            output = input_signal.astype(np.complex128)
        else:
            sigma = np.deg2rad(phase_deg)
            rng = np.random.default_rng(seed_val)
            noise_phase = rng.normal(0.0, sigma, size=len(input_signal))
            output = (input_signal * np.exp(1j * noise_phase)).astype(np.complex128)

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
        deg_key = f"{self.instance_id}_phase_noise_deg"
        seed_key = f"{self.instance_id}_seed"

        if deg_key not in st.session_state:
            st.session_state[deg_key] = self.controls.get("phase_noise_deg", 0)
        if seed_key not in st.session_state:
            st.session_state[seed_key] = self.controls.get("seed", 1234)

        st.slider(
            "Phase Noise (deg)",
            min_value=0,
            max_value=90,
            step=1,
            key=deg_key,
        )
        st.number_input(
            "Seed",
            min_value=0,
            max_value=2**31 - 1,
            step=1,
            key=seed_key,
        )


BLOCK_REGISTRY["phase_noise_simple"] = PhaseNoiseSimpleBlock
