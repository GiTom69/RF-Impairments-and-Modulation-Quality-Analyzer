from __future__ import annotations

from typing import Any

import numpy as np

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.pulse_shaping.pulse_shape import design_pulse_taps
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class MatchedFilterBlock(ProcessingBlock):
    """RX matched filter applying correlation with h*[-n] of the selected pulse shape."""

    block_type: str = "matched_filter"
    display_name: str = "Matched Filter"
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

        if sps <= 1 or input_signal.size == 0:
            output = input_signal.astype(np.complex128)
        else:
            _, taps = design_pulse_taps(filter_type, sps=sps, rolloff=rolloff, span_symbols=span_symbols)
            # Time-reversed conjugate matched filter, scaled by 1/sqrt(sps) for unit symbol gain
            h_mf = np.conj(taps[::-1]) / np.sqrt(sps)
            output = np.convolve(input_signal, h_mf, mode="same").astype(np.complex128)
            # Clear implicit rrc_taps so downstream extract_symbols samples [::sps] directly (no double filtering!)
            context.pop("rrc_taps", None)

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


BLOCK_REGISTRY["matched_filter"] = MatchedFilterBlock
