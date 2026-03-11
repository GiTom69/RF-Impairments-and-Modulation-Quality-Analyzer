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
