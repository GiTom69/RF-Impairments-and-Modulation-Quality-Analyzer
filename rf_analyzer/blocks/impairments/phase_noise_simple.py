from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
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
        self.controls = {"phase_noise_deg": 0.0, "model": "Wiener (1/f^2)", "seed": seed}

    # ------------------------------------------------------------------
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        phase_deg = float(self.get_param("phase_noise_deg", 0.0))
        model = str(self.get_param("model", "Wiener (1/f^2)"))
        seed_val = int(self.get_param("seed", self.seed))

        if phase_deg <= 0 or input_signal.size == 0:
            output = input_signal.astype(np.complex128)
        else:
            sigma = np.deg2rad(phase_deg)
            rng = np.random.default_rng(seed_val)
            if model == "Wiener (1/f^2)":
                sps = max(int(context.get("samples_per_symbol", 1)), 1)
                # Scale step std by 1/sqrt(sps) so per-symbol phase diffusion stays fs-consistent
                steps = rng.normal(0.0, sigma / np.sqrt(sps), size=len(input_signal))
                noise_phase = np.cumsum(steps)
                noise_phase = noise_phase - float(np.mean(noise_phase))
            else:
                noise_phase = rng.normal(0.0, sigma, size=len(input_signal))
            output = (input_signal * np.exp(1j * noise_phase)).astype(np.complex128)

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
        deg_key = f"{self.instance_id}_phase_noise_deg"
        model_key = f"{self.instance_id}_model"
        seed_key = f"{self.instance_id}_seed"

        if deg_key not in st.session_state:
            st.session_state[deg_key] = float(self.controls.get("phase_noise_deg", 0.0))
        if model_key not in st.session_state:
            st.session_state[model_key] = str(self.controls.get("model", "Wiener (1/f^2)"))
        if seed_key not in st.session_state:
            st.session_state[seed_key] = int(self.controls.get("seed", self.seed))

        st.selectbox("Phase Noise Model", ["Wiener (1/f^2)", "White"], key=model_key)
        st.slider(
            "Phase Noise (deg RMS)",
            min_value=0.0,
            max_value=45.0,
            step=0.5,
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
