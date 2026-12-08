from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class ChannelAWGNBlock(ProcessingBlock):
    """Adds AWGN channel noise to the signal."""

    block_type: str = "channel_awgn"
    display_name: str = "Channel (AWGN)"
    bank_category: str = "fixed"

    def __init__(self, instance_id: str | None = None, seed: int = 5678) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"snr_db": 20}

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        snr_db = float(self.get_param("snr_db", 20))

        rng = np.random.default_rng(int(self.seed))
        ref_power = float(context.get("tx_signal_power", 0.0))
        if ref_power <= 0.0:
            ref_power = float(np.mean(np.abs(input_signal) ** 2)) if input_signal.size else 0.0

        if ref_power <= 0.0 or input_signal.size == 0:
            output = input_signal.astype(np.complex128)
        else:
            sps = max(int(context.get("samples_per_symbol", 1)), 1)
            has_matched_filter = (
                context.get("rrc_taps") is not None
                or context.get("use_integrate_and_dump", False)
            )
            osr_scale = float(sps) if has_matched_filter else 1.0
            noise_power = (ref_power * osr_scale) / (10.0 ** (snr_db / 10.0))
            n = len(input_signal)
            sigma = np.sqrt(noise_power / 2.0)
            noise = rng.normal(0.0, sigma, n) + 1j * rng.normal(0.0, sigma, n)
            output = (input_signal + noise).astype(np.complex128)

        return BlockResult(
            output_signal=output,
            symbols=extract_symbols(output, context),
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=np.array([], dtype=np.float64),
            psd_db=np.array([], dtype=np.float64),
            metrics={},
        )

    def render_controls(self) -> None:
        snr_key = f"{self.instance_id}_snr_db"
        if snr_key not in st.session_state:
            st.session_state[snr_key] = self.controls.get("snr_db", 20)
        st.slider("SNR (dB)", min_value=-10, max_value=40, step=1, key=snr_key)


BLOCK_REGISTRY["channel_awgn"] = ChannelAWGNBlock
