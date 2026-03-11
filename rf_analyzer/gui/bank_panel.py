from __future__ import annotations

import streamlit as st

import rf_analyzer  # noqa: F401 — triggers bootstrap so block files exist on disk


_CATEGORY_ORDER = ["RF Impairments", "Pulse Shaping & Filtering"]

_CARD_CSS = """
<style>
.bank-category-header {
    font-size: 1rem;
    font-weight: 700;
    color: #a0aec0;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.5rem;
    margin-bottom: 0.25rem;
}
.bank-card {
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 0.6rem 0.75rem 0.4rem 0.75rem;
    background: #1a202c;
    margin-bottom: 0.25rem;
}
.bank-card-name {
    font-size: 0.9rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 0.3rem;
}
</style>
"""


def render_bank() -> None:
    """Render the Block Bank panel.

    Displays all non-fixed ProcessingBlock types grouped by bank_category.
    Each block shows its display_name and an Add button that appends a new
    instance to the ChainManager's configurable zone.
    """
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY
    from rf_analyzer.chain.manager import ChainManager

    st.markdown(_CARD_CSS, unsafe_allow_html=True)

    st.markdown("### 🔧 Block Bank")

    cm = ChainManager()

    # Build category → [(block_type, cls), ...] map, excluding fixed anchors.
    categories: dict[str, list[tuple[str, type]]] = {}
    for block_type, cls in BLOCK_REGISTRY.items():
        if getattr(cls, "bank_category", "") == "fixed":
            continue
        cat = getattr(cls, "bank_category", "Other")
        categories.setdefault(cat, []).append((block_type, cls))

    if not categories:
        st.info("No impairment blocks are registered yet.")
        return

    # Render categories in defined order, then any extras alphabetically.
    ordered_cats = [c for c in _CATEGORY_ORDER if c in categories]
    ordered_cats += sorted(c for c in categories if c not in _CATEGORY_ORDER)

    for cat in ordered_cats:
        blocks = categories[cat]
        st.markdown(
            f"<div class='bank-category-header'>{cat}</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(max(len(blocks), 1))
        for col, (block_type, cls) in zip(cols, blocks):
            with col:
                st.markdown(
                    f"<div class='bank-card'>"
                    f"<div class='bank-card-name'>{cls.display_name}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                btn_key = f"bank_add_{block_type}"
                if st.button("＋ Add", key=btn_key, use_container_width=True):
                    cm.add_block(block_type)
                    st.rerun()
