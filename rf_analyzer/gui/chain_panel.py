from __future__ import annotations

import streamlit as st

import rf_analyzer  # noqa: F401 — triggers bootstrap so block files exist on disk

_CHAIN_CSS = """
<style>
.chain-header {
    font-size: 0.75rem;
    font-weight: 700;
    color: #e2e8f0;
    text-align: center;
    padding: 0.3rem 0.2rem;
    border-radius: 6px 6px 0 0;
    margin-bottom: 0.15rem;
}
.chain-arrow-cell {
    text-align: center;
    font-size: 1.5rem;
    color: #718096;
    padding-top: 1.6rem;
}
</style>
"""

_VIZ_TYPES = ("spectrum", "constellation", "metrics")


def _viz_key(instance_id: str, viz_type: str) -> str:
    return f"viz_{instance_id}_{viz_type}"


def _init_block_state(instance_id: str) -> None:
    """Ensure viz checkboxes default to False for a block."""
    for vt in _VIZ_TYPES:
        key = _viz_key(instance_id, vt)
        if key not in st.session_state:
            st.session_state[key] = False


def render_chain() -> None:
    """Render the Signal Chain UI panel.

    Displays the full processing chain as a horizontal row of block cards with
    arrows between them.  Fixed anchor blocks (BitSource, IQModulator,
    ChannelAWGN, ADCQuantizer) appear without reorder or remove controls.
    Configurable blocks show ▲ / ▼ / ✕ buttons.  Clicking *Select* on a block
    stores its instance_id in st.session_state["selected_block_id"].  Each
    block also has per-block Spectrum / Constellation / Metrics checkboxes that
    control what is shown in the visualisation area.
    """
    from rf_analyzer.chain.manager import ChainManager

    st.markdown(_CHAIN_CSS, unsafe_allow_html=True)
    st.markdown("### 🔗 Signal Chain")

    cm = ChainManager()
    chain = cm.get_chain()

    if not chain:
        st.info("No blocks in chain.")
        return

    # Initialise global state keys.
    if "selected_block_id" not in st.session_state:
        st.session_state["selected_block_id"] = None

    for block in chain:
        _init_block_state(block.instance_id)

    # Build column width list: [block, arrow, block, arrow, ..., block].
    n = len(chain)
    widths: list[int] = []
    for i in range(2 * n - 1):
        widths.append(3 if i % 2 == 0 else 1)

    cols = st.columns(widths)

    configurable_entries = cm.get_configurable_entries()
    configurable_ids = [e["instance_id"] for e in configurable_entries]

    for i, block in enumerate(chain):
        block_col = cols[i * 2]
        is_selected = st.session_state.get("selected_block_id") == block.instance_id
        is_fixed = cm.is_fixed(block.instance_id)

        with block_col:
            # ---- Block header card ----------------------------------------
            if is_selected:
                header_bg = "#1e4a8a"
                border_col = "#4299e1"
            elif is_fixed:
                header_bg = "#2d3748"
                border_col = "#4a5568"
            else:
                header_bg = "#22303c"
                border_col = "#38a169"

            st.markdown(
                f"<div class='chain-header' "
                f"style='background:{header_bg}; border: 2px solid {border_col};'>"
                f"{block.display_name}"
                f"</div>",
                unsafe_allow_html=True,
            )

            # ---- Select button --------------------------------------------
            select_label = "✔ Selected" if is_selected else "Select"
            if st.button(
                select_label,
                key=f"chain_sel_{block.instance_id}",
                use_container_width=True,
            ):
                st.session_state["selected_block_id"] = block.instance_id
                st.rerun()

            # ---- Reorder / remove buttons (configurable blocks only) ------
            if not is_fixed:
                c_idx = configurable_ids.index(block.instance_id)
                n_cfg = len(configurable_ids)
                btn_cols = st.columns(3)
                with btn_cols[0]:
                    if st.button(
                        "<-",
                        key=f"chain_up_{block.instance_id}",
                        help="Move earlier in chain",
                        disabled=(c_idx == 0),
                        use_container_width=True,
                    ):
                        cm.move_block(block.instance_id, "up")
                        st.rerun()
                with btn_cols[2]:
                    if st.button(
                        "->",
                        key=f"chain_dn_{block.instance_id}",
                        help="Move later in chain",
                        disabled=(c_idx == n_cfg - 1),
                        use_container_width=True,
                    ):
                        cm.move_block(block.instance_id, "down")
                        st.rerun()
                with btn_cols[1]:
                    if st.button(
                        "✕",
                        key=f"chain_rm_{block.instance_id}",
                        help="Remove from chain",
                        use_container_width=True,
                    ):
                        cm.remove_block(block.instance_id)
                        if st.session_state.get("selected_block_id") == block.instance_id:
                            st.session_state["selected_block_id"] = None
                        st.rerun()

            # ---- Viz checkboxes -------------------------------------------
            st.checkbox("Spectrum", key=_viz_key(block.instance_id, "spectrum"))
            st.checkbox("Constellation", key=_viz_key(block.instance_id, "constellation"))
            st.checkbox("Metrics", key=_viz_key(block.instance_id, "metrics"))

        # ---- Arrow between blocks -----------------------------------------
        if i < n - 1:
            with cols[i * 2 + 1]:
                st.markdown(
                    "<div class='chain-arrow-cell'>→</div>",
                    unsafe_allow_html=True,
                )
