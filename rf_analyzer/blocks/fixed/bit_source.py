from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY


def _parse_source_bits(source_type: str, source_input: str, count: int = 4096) -> np.ndarray:
    if source_type == "Random":
        seed = None
        text = source_input.strip()
        if text:
            try:
                seed = int(text)
            except ValueError:
                seed = abs(hash(text)) % (2**32)
        rng = np.random.default_rng(seed)
        return rng.integers(0, 2, size=count, dtype=np.uint8)
    if source_type == "File":
        try:
            with open(source_input, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            return np.zeros(count, dtype=np.uint8)
        filtered = [c for c in text if c in ("0", "1")]
        if not filtered:
            return np.zeros(count, dtype=np.uint8)
        bits = np.array([int(c) for c in filtered], dtype=np.uint8)
        if len(bits) >= count:
            return bits[:count]
        return np.tile(bits, int(np.ceil(count / len(bits))))[:count]
    filtered = [c for c in source_input if c in ("0", "1")]
    if not filtered:
        return np.zeros(count, dtype=np.uint8)
    bits = np.array([int(c) for c in filtered], dtype=np.uint8)
    return np.tile(bits, int(np.ceil(count / len(bits))))[:count]


class BitSourceBlock(ProcessingBlock):
    """Generates or loads source bits for the signal processing chain."""

    block_type: str = "bit_source"
    display_name: str = "Bit Source"
    bank_category: str = "fixed"

    def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
        super().__init__(instance_id=instance_id, seed=seed)
        self.controls = {"source_type": "Random", "source_input": "12345"}

    def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
        source_type_key = f"{self.instance_id}_source_type"
        source_input_key = f"{self.instance_id}_source_input"
        source_type = st.session_state.get(source_type_key, self.controls.get("source_type", "Random"))
        source_input = str(st.session_state.get(source_input_key, self.controls.get("source_input", "12345")))

        tx_bits = _parse_source_bits(source_type, source_input, count=4096)
        context["tx_bits"] = tx_bits

        return BlockResult(
            output_signal=np.array([], dtype=np.complex128),
            symbols=np.array([], dtype=np.complex128),
            ideal_symbols=np.array([], dtype=np.complex128),
            freqs=np.array([], dtype=np.float64),
            psd_db=np.array([], dtype=np.float64),
            metrics={},
        )

    def render_controls(self) -> None:
        source_type_key = f"{self.instance_id}_source_type"
        source_input_key = f"{self.instance_id}_source_input"
        if source_type_key not in st.session_state:
            st.session_state[source_type_key] = self.controls.get("source_type", "Random")
        if source_input_key not in st.session_state:
            st.session_state[source_input_key] = self.controls.get("source_input", "12345")
        st.selectbox("Source Type", ["Random", "File", "binary string"], key=source_type_key)
        current_type = st.session_state.get(source_type_key, "Random")
        if current_type == "Random":
            label = "Seed"
        elif current_type == "File":
            label = "File path"
        else:
            label = "Binary string (0/1)"
        st.text_input(label, key=source_input_key)


BLOCK_REGISTRY["bit_source"] = BitSourceBlock
