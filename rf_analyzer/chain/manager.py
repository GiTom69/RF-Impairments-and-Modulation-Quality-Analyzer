from __future__ import annotations

import importlib
import sys
import uuid
import zlib
from typing import Any

import streamlit as st

from rf_analyzer.blocks.base import ProcessingBlock
from rf_analyzer.blocks.registry import BLOCK_REGISTRY

_FIXED_ANCHORS_FRONT = ["bit_source", "iq_modulator"]
_FIXED_ANCHORS_BACK = ["channel_awgn", "adc_quantizer"]
_FIXED_BLOCK_TYPES = frozenset(_FIXED_ANCHORS_FRONT + _FIXED_ANCHORS_BACK)

_STATE_KEY = "chain_manager_blocks"
_FIXED_IDS_KEY = "chain_manager_fixed_ids"

_BLOCK_MODULES = [
    "rf_analyzer.blocks.fixed.bit_source",
    "rf_analyzer.blocks.fixed.iq_modulator",
    "rf_analyzer.blocks.fixed.channel_awgn",
    "rf_analyzer.blocks.fixed.adc_quantizer",
    "rf_analyzer.blocks.pulse_shaping.rrc_filter",
    "rf_analyzer.blocks.impairments.iq_gain_mismatch",
    "rf_analyzer.blocks.impairments.iq_phase_mismatch",
    "rf_analyzer.blocks.impairments.phase_noise_simple",
    "rf_analyzer.blocks.impairments.pa_nonlinearity_simple",
]


def _ensure_blocks_imported() -> None:
    """Import all block modules to trigger their self-registration in BLOCK_REGISTRY."""
    for mod_name in _BLOCK_MODULES:
        if mod_name not in sys.modules:
            importlib.import_module(mod_name)


class ChainManager:
    """Manages the ordered block pipeline for the RF signal processing chain.

    Fixed chain structure: [BitSource, IQModulator, *configurable*, ChannelAWGN, ADCQuantizer]

    Fixed anchor blocks are always present and cannot be removed or reordered.
    Configurable blocks occupy the middle zone and support add/remove/reorder.

    Chain state is persisted in st.session_state so it survives Streamlit reruns.
    Multiple instances of the same block type are allowed via unique instance_ids.
    """

    def __init__(self) -> None:
        _ensure_blocks_imported()
        if _FIXED_IDS_KEY not in st.session_state:
            st.session_state[_FIXED_IDS_KEY] = {
                bt: str(uuid.uuid4())
                for bt in (_FIXED_ANCHORS_FRONT + _FIXED_ANCHORS_BACK)
            }
        if _STATE_KEY not in st.session_state:
            st.session_state[_STATE_KEY] = []

    # ------------------------------------------------------------------
    def _make_block(self, block_type: str, instance_id: str) -> ProcessingBlock:
        """Instantiate a ProcessingBlock from the registry with a unique per-instance seed."""
        cls = BLOCK_REGISTRY.get(block_type)
        if cls is None:
            raise ValueError(f"Unknown block type: {block_type!r}")
        instance_seed = zlib.crc32(instance_id.encode("utf-8")) & 0x7FFFFFFF
        return cls(instance_id=instance_id, seed=instance_seed)

    # ------------------------------------------------------------------
    def get_chain(self) -> list[ProcessingBlock]:
        """Return the full ordered chain: fixed_front + configurable + fixed_back."""
        fixed_ids: dict[str, str] = st.session_state[_FIXED_IDS_KEY]
        chain: list[ProcessingBlock] = []
        for bt in _FIXED_ANCHORS_FRONT:
            chain.append(self._make_block(bt, fixed_ids[bt]))
        for entry in st.session_state[_STATE_KEY]:
            chain.append(self._make_block(entry["block_type"], entry["instance_id"]))
        for bt in _FIXED_ANCHORS_BACK:
            chain.append(self._make_block(bt, fixed_ids[bt]))
        return chain

    # ------------------------------------------------------------------
    def add_block(self, block_type: str, position: int | None = None) -> str:
        """Add a new configurable block instance to the chain.

        Args:
            block_type: Must be a non-fixed block type registered in BLOCK_REGISTRY.
            position: Index within the configurable zone; appends at end if None.

        Returns:
            The new unique instance_id string.
        """
        if block_type in _FIXED_BLOCK_TYPES:
            raise ValueError(f"Cannot add fixed block type {block_type!r} to configurable zone")
        if block_type not in BLOCK_REGISTRY:
            raise ValueError(f"Unknown block type: {block_type!r}")
        instance_id = str(uuid.uuid4())
        entry: dict[str, str] = {"block_type": block_type, "instance_id": instance_id}
        blocks: list[dict[str, str]] = st.session_state[_STATE_KEY]
        if position is None:
            blocks.append(entry)
        else:
            blocks.insert(max(0, min(position, len(blocks))), entry)
        return instance_id

    # ------------------------------------------------------------------
    def remove_block(self, instance_id: str) -> None:
        """Remove a configurable block by instance_id and purge its session_state keys.

        Raises ValueError if instance_id belongs to a fixed anchor block.
        """
        fixed_ids: dict[str, str] = st.session_state[_FIXED_IDS_KEY]
        if instance_id in fixed_ids.values():
            raise ValueError("Cannot remove fixed anchor blocks from the chain")
        blocks: list[dict[str, str]] = st.session_state[_STATE_KEY]
        st.session_state[_STATE_KEY] = [b for b in blocks if b["instance_id"] != instance_id]

        # Clean up orphaned per-block widget and visualization state keys.
        prefixes = (f"{instance_id}_", f"viz_{instance_id}_")
        suffix = f"_{instance_id}"
        stale_keys = [
            k for k in list(st.session_state.keys())
            if isinstance(k, str) and (k.startswith(prefixes) or k.endswith(suffix))
        ]
        for key in stale_keys:
            del st.session_state[key]
        if st.session_state.get("selected_block_id") == instance_id:
            st.session_state["selected_block_id"] = None

    # ------------------------------------------------------------------
    def move_block(self, instance_id: str, direction: str = "up") -> None:
        """Move a configurable block up or down within the configurable zone.

        Args:
            instance_id: The block to move.
            direction: 'up' moves earlier in the chain; 'down' moves later.

        Raises ValueError if instance_id belongs to a fixed anchor block.
        """
        fixed_ids: dict[str, str] = st.session_state[_FIXED_IDS_KEY]
        if instance_id in fixed_ids.values():
            raise ValueError("Cannot reorder fixed anchor blocks")
        blocks: list[dict[str, str]] = st.session_state[_STATE_KEY]
        idx = next((i for i, b in enumerate(blocks) if b["instance_id"] == instance_id), None)
        if idx is None:
            return
        if direction == "up" and idx > 0:
            blocks[idx], blocks[idx - 1] = blocks[idx - 1], blocks[idx]
        elif direction == "down" and idx < len(blocks) - 1:
            blocks[idx], blocks[idx + 1] = blocks[idx + 1], blocks[idx]

    # ------------------------------------------------------------------
    def get_configurable_entries(self) -> list[dict[str, str]]:
        """Returns the raw {block_type, instance_id} list for configurable blocks."""
        return st.session_state.get(_STATE_KEY, [])

    # ------------------------------------------------------------------
    def is_fixed(self, instance_id: str) -> bool:
        """Returns True if instance_id belongs to a fixed anchor block."""
        fixed_ids: dict[str, str] = st.session_state.get(_FIXED_IDS_KEY, {})
        return instance_id in fixed_ids.values()

    # ------------------------------------------------------------------
    def get_fixed_instance_id(self, block_type: str) -> str | None:
        """Returns the stable instance_id for a fixed anchor block type, or None."""
        fixed_ids: dict[str, str] = st.session_state.get(_FIXED_IDS_KEY, {})
        return fixed_ids.get(block_type)
