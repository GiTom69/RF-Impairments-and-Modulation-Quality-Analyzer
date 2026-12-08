from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

_CONSTELLATION_SIZE_PX = 320
_SECTION_TITLE_MIN_HEIGHT_PX = 180
_MAX_SPECTRUM_POINTS = 2048

_SHARED_CSS = """
<style>
.section-title-column {
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: visible;
    box-sizing: border-box;
}
.section-title-rotated {
    display: inline-block;
    transform: rotate(90deg);
    transform-origin: center center;
    white-space: nowrap;
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1;
    color: var(--text-color);
}
div[data-testid="stPlotlyChart"] {
    border: 1px solid rgba(128, 128, 128, 0.45);
    border-radius: 6px;
    padding: 2px;
    display: block;
    box-sizing: border-box;
    margin-bottom: 8px;
}
</style>
"""


def _begin_section(
    title: str,
    min_height_px: int = _SECTION_TITLE_MIN_HEIGHT_PX,
    top_padding_px: int = 0,
):
    reserved_height_px = max(min_height_px, 14 * len(title) + top_padding_px)
    title_col, content_col = st.columns([1, 24])
    with title_col:
        st.markdown(
            (
                f"<div class='section-title-column' style='min-height:{reserved_height_px}px; padding-top:{top_padding_px}px;'>"
                f"<div class='section-title-rotated'>{title}</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
    return content_col


def _get_sorted_spectrum(stage: dict) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(stage["freqs"])
    freqs = np.asarray(stage["freqs"], dtype=np.float64)[order]
    psd_db = np.asarray(stage["psd_db"], dtype=np.float64)[order]
    return freqs, psd_db


def _downsample_spectrum(
    freqs: np.ndarray,
    psd_db: np.ndarray,
    max_points: int = _MAX_SPECTRUM_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Peak-preserving min/max bin decimation to keep Plotly payloads fast."""
    n = len(freqs)
    if n <= max_points or max_points < 4:
        return freqs, psd_db
    bins = max_points // 2
    trim = (n // bins) * bins
    f_blocks = freqs[:trim].reshape(bins, -1)
    p_blocks = psd_db[:trim].reshape(bins, -1)
    min_idx = np.argmin(p_blocks, axis=1)
    max_idx = np.argmax(p_blocks, axis=1)
    rows = np.arange(bins)
    f_out = np.empty(bins * 2, dtype=np.float64)
    p_out = np.empty(bins * 2, dtype=np.float64)
    first_is_min = min_idx <= max_idx
    f_lo = np.where(first_is_min, f_blocks[rows, min_idx], f_blocks[rows, max_idx])
    p_lo = np.where(first_is_min, p_blocks[rows, min_idx], p_blocks[rows, max_idx])
    f_hi = np.where(first_is_min, f_blocks[rows, max_idx], f_blocks[rows, min_idx])
    p_hi = np.where(first_is_min, p_blocks[rows, max_idx], p_blocks[rows, min_idx])
    f_out[0::2] = f_lo
    f_out[1::2] = f_hi
    p_out[0::2] = p_lo
    p_out[1::2] = p_hi
    return f_out, p_out


def _get_spectrum_y_range(psd_db: np.ndarray) -> list[float]:
    finite_psd = np.asarray(psd_db)[np.isfinite(psd_db)]
    if finite_psd.size == 0:
        return [-120.0, 0.0]
    auto_min = float(np.min(finite_psd))
    auto_max = float(np.max(finite_psd))
    padding = max((auto_max - auto_min) * 0.08, 3.0)
    y_max = auto_max + padding
    y_min = max(auto_min - padding, y_max - 120.0)
    if y_min >= y_max:
        return [y_max - 60.0, y_max]
    return [y_min, y_max]


def _render_spectrum_figure(stage: dict, show_obw: bool, show_acpr: bool) -> go.Figure:
    freqs, psd_db = _get_sorted_spectrum(stage)
    freqs_plot, psd_plot = _downsample_spectrum(freqs, psd_db)
    obw_hz = float(stage.get("obw_hz", 0.0))
    obw_bounds = stage.get("obw_bounds_hz")
    acpr_db = float(stage.get("acpr_db", 0.0))

    fig = go.Figure(go.Scattergl(x=freqs_plot, y=psd_plot, mode="lines", name="PSD"))
    fig.update_layout(
        title=dict(text="Spectrum", x=0.5, xanchor="center", y=0.98, yanchor="top"),
        xaxis_title="Frequency (Hz)",
        yaxis_title="PSD (dB/Hz)",
        margin=dict(l=5, r=5, t=28, b=5),
        height=260,
        yaxis=dict(range=_get_spectrum_y_range(psd_plot), autorange=False),
    )
    if show_obw and obw_hz > 0:
        if obw_bounds and len(obw_bounds) == 2:
            x0, x1 = float(obw_bounds[0]), float(obw_bounds[1])
        else:
            x0, x1 = -obw_hz / 2.0, obw_hz / 2.0
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="LightGreen",
            opacity=0.22,
            line_width=0,
        )
    if show_acpr:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.98,
            y=0.95,
            text=f"ACPR {acpr_db:.2f} dB",
            showarrow=False,
        )
    return fig


def _render_constellation_figure(stage: dict, show_ideal: bool) -> go.Figure:
    fig = go.Figure()
    symbols = np.asarray(stage["symbols"], dtype=np.complex128)
    ideal_raw = np.asarray(stage["ideal_symbols"], dtype=np.complex128)

    fig.add_trace(
        go.Scattergl(
            x=symbols.real,
            y=symbols.imag,
            mode="markers",
            name="Received",
            showlegend=False,
            marker=dict(size=5, opacity=0.75),
        )
    )

    max_coord = 1.0
    if symbols.size > 0:
        max_coord = max(
            max_coord,
            float(np.max(np.abs(symbols.real))),
            float(np.max(np.abs(symbols.imag))),
        )

    if show_ideal and ideal_raw.size > 0:
        unique_ideal = np.unique(np.round(ideal_raw, 6))
        max_coord = max(
            max_coord,
            float(np.max(np.abs(unique_ideal.real))),
            float(np.max(np.abs(unique_ideal.imag))),
        )
        fig.add_trace(
            go.Scatter(
                x=unique_ideal.real,
                y=unique_ideal.imag,
                mode="markers",
                name="Ideal",
                showlegend=False,
                marker=dict(size=7, symbol="x", color="#e53e3e"),
            )
        )

    axis_limit = max(1.2, 1.15 * max_coord)
    fig.update_layout(
        title=dict(text="Constellation", x=0.5, xanchor="center", y=0.98, yanchor="top", font=dict(size=12)),
        xaxis_title="I",
        yaxis_title="Q",
        margin=dict(l=35, r=35, t=30, b=35),
        showlegend=False,
        width=_CONSTELLATION_SIZE_PX,
        height=_CONSTELLATION_SIZE_PX,
        xaxis=dict(
            range=[-axis_limit, axis_limit],
            constrain="domain",
            automargin=False,
            autorange=False,
            scaleanchor="y",
        ),
        yaxis=dict(
            range=[-axis_limit, axis_limit],
            constrain="domain",
            scaleratio=1,
            automargin=False,
            autorange=False,
        ),
    )
    return fig


def _get_viz_enabled(instance_id: str | None, viz_type: str) -> bool:
    if instance_id is None:
        return False
    return bool(st.session_state.get(f"viz_{instance_id}_{viz_type}", False))


def _format_db_metric(value: float) -> str:
    if np.isinf(value):
        return "∞ dB" if value > 0 else "-∞ dB"
    return f"{value:.2f} dB"


def render_visualizations(stage_results: list[dict]) -> None:
    st.markdown(_SHARED_CSS, unsafe_allow_html=True)
    content_col = _begin_section("Visualizations", min_height_px=360, top_padding_px=48)
    with content_col:
        toggle_cols = st.columns([2, 2, 2, 10])
        with toggle_cols[0]:
            show_obw = st.toggle("Show OBW", value=False, key="viz_toggle_obw")
        with toggle_cols[1]:
            show_acpr = st.toggle("Show ACPR", value=False, key="viz_toggle_acpr")
        with toggle_cols[2]:
            show_ideal = st.toggle("Show ideal symbols", value=False, key="viz_toggle_ideal")

        enabled: list[tuple[dict, bool, bool]] = []
        for stage in stage_results:
            iid = stage.get("instance_id")
            show_s = _get_viz_enabled(iid, "spectrum")
            show_c = _get_viz_enabled(iid, "constellation")
            if show_s or show_c:
                enabled.append((stage, show_s, show_c))

        if not enabled:
            st.info(
                "Enable **Spectrum** or **Constellation** checkboxes on a block "
                "in the Signal Chain above to view visualizations here."
            )
            return

        cols = st.columns(len(enabled))
        for col, (stage, show_s, show_c) in zip(cols, enabled):
            with col:
                st.markdown(f"**{stage['name']}**")
                if show_s:
                    st.plotly_chart(
                        _render_spectrum_figure(stage, show_obw, show_acpr),
                        use_container_width=True,
                        config={"displayModeBar": "hover"},
                        key=f"spectrum_{stage.get('instance_id', stage['name'])}",
                    )
                if show_c:
                    st.plotly_chart(
                        _render_constellation_figure(stage, show_ideal),
                        use_container_width=False,
                        config={"displayModeBar": "hover"},
                        key=f"constellation_{stage.get('instance_id', stage['name'])}",
                    )


def render_metrics(stage_results: list[dict]) -> None:
    enabled_stages: list[dict] = [
        stage for stage in stage_results
        if _get_viz_enabled(stage.get("instance_id"), "metrics")
    ]

    content_col = _begin_section("Metrics", min_height_px=220)
    with content_col:
        if not enabled_stages:
            st.info(
                "Enable **Metrics** checkboxes on a block "
                "in the Signal Chain above to view metrics here."
            )
            return

        cols = st.columns(len(enabled_stages))
        for col, stage in zip(cols, enabled_stages):
            with col:
                metrics = stage["metrics"]
                left_metrics = [
                    ("ACPR", f"{stage.get('acpr_db', 0.0):.2f} dB"),
                    ("OBW", f"{stage.get('obw_hz', 0.0) / 1e3:.1f} kHz"),
                    ("MER / SNR", _format_db_metric(float(metrics.get("mer_db", metrics["snr_db"])))),
                ]
                right_metrics = [
                    ("EVM %", f"{metrics['evm_percent']:.4f}"),
                    ("EVM (dB)", f"{metrics['evm_db']:.2f}"),
                    ("BER", f"{metrics['ber']:.6f}"),
                ]
                st.markdown(f"**{stage['name']}**")
                metric_columns = st.columns(2)
                for metric_column, metric_group in zip(metric_columns, [left_metrics, right_metrics]):
                    with metric_column:
                        for label, value in metric_group:
                            st.markdown(
                                (
                                    "<div style='font-size:1.00rem; line-height:1.1; margin:0 0 0.2rem 0;'>"
                                    f"<span style='font-weight:600'>{label}:</span> {value}"
                                    "</div>"
                                ),
                                unsafe_allow_html=True,
                            )


def render_information_chain(config_summary: dict) -> None:
    content_col = _begin_section("Information Chain", min_height_px=240)
    with content_col:
        items = [
            ("node", "BITS SOURCE", config_summary["bits_source"]),
            ("arrow", "→", ""),
            ("node", "IQ MODULATOR", config_summary["iq_modulator"]),
            ("arrow", "→", ""),
            ("node", "IMPAIRMENTS", config_summary["impairments"]),
            ("arrow", "→", ""),
            ("node", "CHANNEL", config_summary["channel"]),
            ("arrow", "→", ""),
            ("node", "ADC QUANT", config_summary["adc"]),
            ("arrow", "→", ""),
            ("node", "BITS DEST", config_summary["bits_dest"]),
        ]
        widths = [4 if kind == "node" else 1 for kind, _, _ in items]
        for col, (kind, title, subtitle) in zip(st.columns(widths), items):
            with col:
                if kind == "arrow":
                    st.markdown("### →")
                else:
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        if subtitle:
                            st.caption(subtitle)
