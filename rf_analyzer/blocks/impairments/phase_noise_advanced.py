from __future__ import annotations

from typing import Any

import numpy as np

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY

DECADES_HZ: list[tuple[str, float, float]] = [
    ("pn_10hz", 10.0, -30.0),
    ("pn_100hz", 100.0, -40.0),
    ("pn_1khz", 1e3, -60.0),
    ("pn_10khz", 1e4, -80.0),
    ("pn_100khz", 1e5, -100.0),
    ("pn_1mhz", 1e6, -120.0),
]


class PhaseNoiseAdvancedBlock(ProcessingBlock):
    """Applies FFT-shaped SSB phase noise from a custom logarithmic decade profile."""

    block_type: str = "phase_noise_advanced"
    display_name: str = "Phase Noise (Adv)"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls: dict[str, Any] = {
            **{key: default_db for key, _, default_db in DECADES_HZ},
            "seed": seed,
        }

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        n = len(input_signal)
        if n == 0:
            return BlockResult(output_signal=input_signal.astype(np.complex128))

        fs = float(context.get("sampling_rate_hz", 8e6))
        seed_val = int(self.get_param("seed", self.seed))
        decade_freqs = np.array([1.0] + [f for _, f, _ in DECADES_HZ], dtype=np.float64)
        decade_db = np.array(
            [0.0] + [float(self.get_param(k, default_db)) for k, _, default_db in DECADES_HZ],
            dtype=np.float64,
        )

        # Build frequency grid for rfft (0 .. fs/2)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        df = fs / float(n)
        log_f = np.log10(np.maximum(freqs, 1.0))
        log_dec = np.log10(decade_freqs)

        # Piecewise-linear interpolation of L(f) [dBc/Hz] in log-frequency
        l_db = np.interp(log_f, log_dec, decade_db)
        # Convert SSB L(f) [dBc/Hz] to two-sided phase PSD S_phi(f) = 2 * 10^(L/10) [rad^2/Hz]
        s_phi = 2.0 * (10.0 ** (l_db / 10.0))
        s_phi[0] = 0.0  # No DC phase offset

        rng = np.random.default_rng(seed_val)
        n_bins = len(freqs)
        # Complex Gaussian spectrum for real IFFT (std per real/imag = 1/sqrt(2))
        white_spec = (rng.normal(0.0, 1.0, n_bins) + 1j * rng.normal(0.0, 1.0, n_bins)) / np.sqrt(2.0)
        white_spec[0] = 0.0
        if n % 2 == 0:
            white_spec[-1] = float(rng.normal(0.0, 1.0))

        # Scale so Var(phi[n]) = integral S_phi(f) df
        shaped_spec = white_spec * np.sqrt(s_phi * df) * (n / np.sqrt(2.0))
        phase_noise = np.fft.irfft(shaped_spec, n=n)
        phase_noise = phase_noise - float(np.mean(phase_noise))

        output = (input_signal * np.exp(1j * phase_noise)).astype(np.complex128)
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


BLOCK_REGISTRY["phase_noise_advanced"] = PhaseNoiseAdvancedBlock
