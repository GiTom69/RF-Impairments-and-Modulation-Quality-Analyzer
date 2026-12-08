from __future__ import annotations

import streamlit as st


_CATEGORY_ORDER = ["Pulse Shaping", "RF Impairments", "Pulse Shaping & Filtering"]

_CARD_CSS = """
<style>
.bank-category-header {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-color);
    opacity: 0.75;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.5rem;
    margin-bottom: 0.25rem;
}
.bank-card {
    border: 1px solid rgba(128, 128, 128, 0.35);
    border-radius: 8px;
    padding: 0.6rem 0.75rem 0.4rem 0.75rem;
    background: var(--secondary-background-color);
    margin-bottom: 0.25rem;
}
.bank-card-name {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text-color);
    margin-bottom: 0.3rem;
}
</style>
"""


def render_bank(cm=None) -> None:
    """Render the Block Bank panel.

    Displays all non-fixed ProcessingBlock types grouped by bank_category.
    Each block shows its display_name and an Add button using on_click callbacks
    to avoid redundant reruns.
    """
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY
    if cm is None:
        from rf_analyzer.chain.manager import ChainManager
        cm = ChainManager()

    st.markdown(_CARD_CSS, unsafe_allow_html=True)
    st.markdown("### 🔧 Block Bank")

    categories: dict[str, list[tuple[str, type]]] = {}
    for block_type, cls in BLOCK_REGISTRY.items():
        if getattr(cls, "bank_category", "") == "fixed":
            continue
        cat = getattr(cls, "bank_category", "Other")
        categories.setdefault(cat, []).append((block_type, cls))

    if not categories:
        st.info("No impairment blocks are registered yet.")
        return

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
                st.button(
                    "＋ Add",
                    key=f"bank_add_{block_type}",
                    on_click=cm.add_block,
                    args=(block_type,),
                    use_container_width=True,
                )
