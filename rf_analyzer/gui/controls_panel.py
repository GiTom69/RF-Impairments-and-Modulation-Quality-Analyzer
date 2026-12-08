from __future__ import annotations

import streamlit as st


def _begin_section(title: str):
    title_col, content_col = st.columns([1, 24])
    with title_col:
        st.markdown(
            f"<div class='section-title-column'><div class='section-title-rotated'>{title}</div></div>",
            unsafe_allow_html=True,
        )
    return content_col


def render_controls(cm=None) -> None:
    """Render the Settings Panel for the currently selected block."""
    if cm is None:
        from rf_analyzer.chain.manager import ChainManager
        cm = ChainManager()

    content_col = _begin_section("Settings")
    with content_col:
        selected_id = st.session_state.get("selected_block_id")

        if not selected_id:
            st.markdown("#### ⚙️ Settings")
            st.info("Select a block in the Signal Chain above to configure its settings here.")
        else:
            chain = cm.get_chain()
            selected_block = next(
                (b for b in chain if b.instance_id == selected_id), None
            )

            if selected_block is None:
                st.session_state["selected_block_id"] = None
                st.markdown("#### ⚙️ Settings")
                st.info("Select a block in the Signal Chain above to configure its settings here.")
            else:
                st.markdown(f"#### ⚙️ {selected_block.display_name}")
                selected_block.render_controls()
