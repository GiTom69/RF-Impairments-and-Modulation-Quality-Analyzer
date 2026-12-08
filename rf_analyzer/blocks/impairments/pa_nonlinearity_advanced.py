from __future__ import annotations

from typing import Any

import numpy as np

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock, extract_symbols
from rf_analyzer.blocks.registry import BLOCK_REGISTRY

PA_MODELS = [
    "Ideal Linear",
    "Hard Limiter",
    "Polynomial Nonlinear",
    "Gain Compression",
    "Rapp",
    "Soft Saturation (Tanh)",
]


def evaluate_am_am(
    mag: np.ndarray,
    model: str,
    gain_db: float = 0.0,
    sat_level: float = 1.0,
    smoothness_p: float = 2.0,
    ip3_db: float = 10.0,
    p1db_db: float = 0.0,
) -> np.ndarray:
    """Evaluate polar-envelope AM-AM output magnitude for any of the 6 PA models."""
    r = np.asarray(mag, dtype=np.float64)
    g = 10.0 ** (gain_db / 20.0)
    a_sat = max(float(sat_level), 1e-6)

    if model == "Ideal Linear":
        return g * r

    if model == "Hard Limiter":
        return np.minimum(g * r, a_sat)

    if model == "Polynomial Nonlinear":
        # 3rd-order memoryless nonlinearity: y = g*r - a3*(g*r)^3, clamped at turn-around peak
        a_ip3 = max(10.0 ** (ip3_db / 20.0), 1e-6)
        # IIP3 occurs where g*r = (4/3) * a3 * (g*r)^3 -> a3 = 4 / (3 * (g*a_ip3)^2)
        u = g * r
        a3 = 4.0 / (3.0 * (g * a_ip3) ** 2)
        u_peak = 1.0 / np.sqrt(3.0 * a3)
        u_eff = np.minimum(u, u_peak)
        return np.maximum(u_eff - a3 * (u_eff ** 3), 0.0)

    if model == "Gain Compression":
        # Smooth 1 dB gain compression: y = g*r / sqrt(1 + (r / A_c)^2)
        # 1 dB compression at r = A_1dB -> 1/sqrt(1 + (A_1dB/A_c)^2) = 10^(-1/20)
        # -> (A_1dB/A_c)^2 = 10^(1/10) - 1 = 0.2589254 -> A_c = A_1dB / sqrt(0.2589254)
        a_1db = max(10.0 ** (p1db_db / 20.0), 1e-6)
        a_c = a_1db / np.sqrt(10.0 ** 0.1 - 1.0)
        return (g * r) / np.sqrt(1.0 + (r / a_c) ** 2)

    if model == "Rapp":
        p = max(float(smoothness_p), 0.5)
        u = g * r
        return u / ((1.0 + (u / a_sat) ** (2.0 * p)) ** (1.0 / (2.0 * p)))

    # Soft Saturation (Tanh)
    return a_sat * np.tanh((g * r) / a_sat)


class PANonlinearityAdvancedBlock(ProcessingBlock):
    """Polar-envelope PA nonlinearity with 6 selectable AM-AM models and live transfer preview."""

    block_type: str = "pa_nonlinearity_advanced"
    display_name: str = "PA Nonlinearity (Adv)"
    bank_category: str = "RF Impairments"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls: dict[str, Any] = {
            "model": "Rapp",
            "gain_db": 0.0,
            "sat_level": 1.2,
            "smoothness_p": 2.0,
            "ip3_db": 10.0,
            "p1db_db": 0.0,
        }

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        model = str(self.get_param("model", "Rapp"))
        gain_db = float(self.get_param("gain_db", 0.0))
        sat_level = float(self.get_param("sat_level", 1.2))
        smoothness_p = float(self.get_param("smoothness_p", 2.0))
        ip3_db = float(self.get_param("ip3_db", 10.0))
        p1db_db = float(self.get_param("p1db_db", 0.0))

        mag = np.abs(input_signal)
        out_mag = evaluate_am_am(
            mag,
            model=model,
            gain_db=gain_db,
            sat_level=sat_level,
            smoothness_p=smoothness_p,
            ip3_db=ip3_db,
            p1db_db=p1db_db,
        )
        safe_mag = np.where(mag > 1e-15, mag, 1.0)
        scale = np.where(mag > 1e-15, out_mag / safe_mag, 0.0)
        output = (input_signal * scale).astype(np.complex128)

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


BLOCK_REGISTRY["pa_nonlinearity_advanced"] = PANonlinearityAdvancedBlock
