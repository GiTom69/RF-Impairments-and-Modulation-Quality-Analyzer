from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


def design_rrc_taps(sps: int, rolloff: float = 0.35, span_symbols: int = 8) -> np.ndarray:
    """Design a unit-energy Root-Raised-Cosine (RRC) FIR filter in pure NumPy."""
    sps = max(int(sps), 1)
    alpha = float(np.clip(rolloff, 1e-4, 1.0))
    span_symbols = max(int(span_symbols), 2)
    num_taps = span_symbols * sps + 1
    t = (np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0) / float(sps)

    taps = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            taps[i] = 1.0 - alpha + (4.0 * alpha / np.pi)
        elif abs(abs(4.0 * alpha * ti) - 1.0) < 1e-9:
            taps[i] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha))
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            taps[i] = num / den

    energy = float(np.sqrt(np.sum(taps ** 2)))
    if energy > 0.0:
        taps /= energy
    return taps


class RRCFilterBlock(ProcessingBlock):
    """Root-Raised-Cosine (RRC) TX pulse-shaping filter with matched-filter metadata."""

    block_type: str = "rrc_filter"
    display_name: str = "RRC Pulse Shaping"
    bank_category: str = "Pulse Shaping"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"rolloff": 0.35, "span_symbols": 8}

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        rolloff = float(self.get_param("rolloff", 0.35))
        span_symbols = int(self.get_param("span_symbols", 8))
        sps = max(int(context.get("samples_per_symbol", 1)), 1)

        tx_symbols = context.get("tx_symbols")
        if tx_symbols is None or len(tx_symbols) == 0:
            tx_symbols = input_signal[::sps]

        if sps <= 1 or len(tx_symbols) == 0:
            context.pop("rrc_taps", None)
            output = input_signal.astype(np.complex128)
        else:
            taps = design_rrc_taps(sps=sps, rolloff=rolloff, span_symbols=span_symbols)
            upsampled = np.zeros(len(tx_symbols) * sps, dtype=np.complex128)
            upsampled[::sps] = tx_symbols
            output = (np.convolve(upsampled, taps, mode="same") * np.sqrt(sps)).astype(np.complex128)
            # Matched filter taps scaled by 1/sqrt(sps) so combined TX*RX gain == sum(taps^2) == 1.0
            context["rrc_taps"] = taps / np.sqrt(sps)
            context["tx_signal_power"] = float(np.mean(np.abs(output) ** 2)) if output.size else 1.0

        return BlockResult(
            output_signal=output,
            symbols=extract_symbols(output, context),
            ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
            freqs=np.array([], dtype=np.float64),
            psd_db=np.array([], dtype=np.float64),
            metrics={},
        )

    def render_controls(self) -> None:
        ro_key = f"{self.instance_id}_rolloff"
        sp_key = f"{self.instance_id}_span_symbols"
        if ro_key not in st.session_state:
            st.session_state[ro_key] = float(self.controls.get("rolloff", 0.35))
        if sp_key not in st.session_state:
            st.session_state[sp_key] = int(self.controls.get("span_symbols", 8))
        st.slider("Rolloff Factor (alpha)", min_value=0.1, max_value=1.0, step=0.05, key=ro_key)
        st.slider("Filter Span (symbols)", min_value=4, max_value=16, step=2, key=sp_key)


BLOCK_REGISTRY["rrc_filter"] = RRCFilterBlock
