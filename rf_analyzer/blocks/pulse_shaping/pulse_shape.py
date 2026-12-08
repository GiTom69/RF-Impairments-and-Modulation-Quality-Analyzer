from __future__ import annotations

from typing import Any

import numpy as np

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.pulse_shaping.rrc_filter import design_rrc_taps
from rf_analyzer.blocks.registry import BLOCK_REGISTRY

PULSE_FILTERS = [
    "Root Raised Cosine",
    "Raised Cosine",
    "Gaussian",
    "Sinc",
    "Rectangular",
]


def design_pulse_taps(
    filter_type: str,
    sps: int,
    rolloff: float = 0.35,
    span_symbols: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Design a unit-energy pulse-shaping FIR filter in pure NumPy.

    Returns (t_symbols, taps) where sum(taps**2) == 1.0.
    """
    sps = max(int(sps), 1)
    alpha = float(np.clip(rolloff, 0.05, 0.99))
    span_symbols = max(int(span_symbols), 2)
    num_taps = span_symbols * sps + 1
    t = (np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0) / float(sps)

    if filter_type == "Root Raised Cosine":
        taps = design_rrc_taps(sps=sps, rolloff=alpha, span_symbols=span_symbols)
        return t, taps

    if filter_type == "Raised Cosine":
        taps = np.zeros_like(t)
        for i, ti in enumerate(t):
            denom = 1.0 - (2.0 * alpha * ti) ** 2
            if abs(denom) < 1e-9:
                taps[i] = (np.pi / 4.0) * np.sinc(1.0 / (2.0 * alpha))
            else:
                taps[i] = np.sinc(ti) * np.cos(np.pi * alpha * ti) / denom
    elif filter_type == "Gaussian":
        # Map rolloff slider (0.1..0.9) directly to BT product
        bt = alpha
        sigma_t = np.sqrt(np.log(2.0)) / (2.0 * np.pi * bt)
        taps = np.exp(-0.5 * (t / sigma_t) ** 2)
    elif filter_type == "Sinc":
        window = np.hanning(num_taps)
        taps = np.sinc(t) * window
    else:
        # Rectangular NRZ pulse of width 1 symbol centered at t=0
        taps = np.where(np.abs(t) <= 0.5, 1.0, 0.0)

    energy = float(np.sqrt(np.sum(taps ** 2)))
    if energy > 0.0:
        taps = taps / energy
    return t, taps


class PulseShapeBlock(ProcessingBlock):
    """TX pulse-shaping filter supporting Rectangular, RC, RRC, Gaussian, and Sinc."""

    block_type: str = "pulse_shape"
    display_name: str = "Pulse Shape"
    bank_category: str = "Pulse Shaping"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls: dict[str, Any] = {
            "filter_type": "Root Raised Cosine",
            "rolloff": 0.35,
            "span_symbols": 8,
        }

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        filter_type = str(self.get_param("filter_type", "Root Raised Cosine"))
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
            _, taps = design_pulse_taps(filter_type, sps=sps, rolloff=rolloff, span_symbols=span_symbols)
            upsampled = np.zeros(len(tx_symbols) * sps, dtype=np.complex128)
            upsampled[::sps] = tx_symbols
            output = (np.convolve(upsampled, taps, mode="same") * np.sqrt(sps)).astype(np.complex128)

            # For RRC, store matched taps so upstream stages still extract clean symbols;
            # an explicit MatchedFilterBlock downstream will clear rrc_taps after filtering.
            if filter_type == "Root Raised Cosine":
                context["rrc_taps"] = taps / np.sqrt(sps)
            else:
                # Normalize peak at symbol center so direct [::sps] sampling preserves amplitude
                center_gain = float(taps[len(taps) // 2]) * np.sqrt(sps)
                if abs(center_gain) > 1e-9:
                    output = (output / center_gain).astype(np.complex128)
                context.pop("rrc_taps", None)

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
        return None


BLOCK_REGISTRY["pulse_shape"] = PulseShapeBlock
