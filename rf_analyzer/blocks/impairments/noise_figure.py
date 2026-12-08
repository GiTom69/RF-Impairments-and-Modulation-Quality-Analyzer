from __future__ import annotations

from typing import Any

import numpy as np

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


class NoiseFigureBlock(ProcessingBlock):
    """Adds receiver thermal noise proportional to excess noise factor (F - 1) = 10^(NF/10) - 1."""

    block_type: str = "noise_figure"
    display_name: str = "Noise Figure (NF)"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls: dict[str, Any] = {
            "nf_db": 0.0,
            "noise_floor_db": -28.0,
            "seed": seed,
        }

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        nf_db = max(float(self.get_param("nf_db", 0.0)), 0.0)
        noise_floor_db = float(self.get_param("noise_floor_db", -28.0))
        seed_val = int(self.get_param("seed", self.seed))

        if nf_db <= 0.0 or input_signal.size == 0:
            output = input_signal.astype(np.complex128)
        else:
            f_lin = 10.0 ** (nf_db / 10.0)
            ref_power = float(context.get("tx_signal_power", 1.0))
            if ref_power <= 0.0:
                ref_power = 1.0
            base_floor = ref_power * (10.0 ** (noise_floor_db / 10.0))
            sps = max(int(context.get("samples_per_symbol", 1)), 1)
            has_matched = (
                context.get("rrc_taps") is not None
                or context.get("use_integrate_and_dump", False)
            )
            osr_scale = float(sps) if has_matched else 1.0
            noise_power = base_floor * (f_lin - 1.0) * osr_scale
            sigma = np.sqrt(noise_power / 2.0)
            rng = np.random.default_rng(seed_val)
            noise = rng.normal(0.0, sigma, len(input_signal)) + 1j * rng.normal(0.0, sigma, len(input_signal))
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
        return None


BLOCK_REGISTRY["noise_figure"] = NoiseFigureBlock
