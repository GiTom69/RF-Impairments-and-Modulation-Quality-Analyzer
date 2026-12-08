from __future__ import annotations

import abc
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BlockResult:
    """Result produced by a ProcessingBlock after processing a signal."""
    output_signal: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
    symbols: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
    ideal_symbols: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
    freqs: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    psd_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    metrics: dict[str, Any] = field(default_factory=dict)


def _has_streamlit_context() -> bool:
    """Return True only when running inside an active Streamlit ScriptRunContext."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def extract_symbols(signal: np.ndarray, context: dict[str, Any]) -> np.ndarray:
    """Extract symbol-rate samples from a complex baseband waveform."""
    if signal.size == 0:
        return np.array([], dtype=np.complex128)
    sps = max(int(context.get("samples_per_symbol", 1)), 1)
    rrc_taps = context.get("rrc_taps")
    if rrc_taps is not None and len(rrc_taps) > 0:
        matched = np.convolve(signal, rrc_taps, mode="same")
        return matched[::sps].astype(np.complex128)
    if sps > 1 and context.get("use_integrate_and_dump", False):
        n_sym = len(signal) // sps
        if n_sym > 0:
            return signal[: n_sym * sps].reshape(n_sym, sps).mean(axis=1).astype(np.complex128)
    return signal[::sps].astype(np.complex128)


class ProcessingBlock(abc.ABC):
    """Abstract base class for all signal processing blocks in the chain."""

    block_type: str = ""
    display_name: str = ""
    bank_category: str = ""

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        self.instance_id: str = instance_id if instance_id is not None else str(uuid.uuid4())
        self.seed: int = seed
        self.controls: dict[str, Any] = {}
        self.viz_enabled: dict[str, bool] = {
            "spectrum": False,
            "constellation": False,
            "metrics": False,
        }

    def get_param(self, name: str, default: Any = None) -> Any:
        """Read parameter from Streamlit session_state when active, else self.controls."""
        fallback = self.controls.get(name, default)
        if _has_streamlit_context():
            import streamlit as st
            return st.session_state.get(f"{self.instance_id}_{name}", fallback)
        return fallback

    @abc.abstractmethod
    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> "BlockResult":
        """Process the input signal and return a BlockResult.

        Args:
            input_signal: Complex128 numpy array of the input signal.
            context: Shared context dict (e.g., ideal_symbols, bits, sample_rate).

        Returns:
            BlockResult containing the processed signal and computed metrics.
        """

    @abc.abstractmethod
    def render_controls(self) -> None:
        """Render Streamlit controls for this block.

        All widget keys must be prefixed with self.instance_id to ensure
        uniqueness across multiple instances of the same block type.
        """
