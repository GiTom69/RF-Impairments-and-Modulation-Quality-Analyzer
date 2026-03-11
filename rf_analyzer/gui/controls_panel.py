from __future__ import annotations

import streamlit as st

import rf_analyzer  # noqa: F401 — triggers bootstrap so block files exist on disk


DEFAULT_CONTROLS = {
	"source_type": "Random",
	"source_input": "12345",
	"modulation_type": "16-QAM",
	"samples_per_symbol": 8,
	"iq_gain_mismatch_db": 0,
	"iq_phase_mismatch_deg": 0,
	"phase_noise_deg": 0,
	"pa_1dbcp_dbm": 10.0,
	"clipping_enabled": False,
	"snr_db": 20,
	"adc_bits": 12,
}


def _begin_section(title: str):
	st.markdown(
		"""
		<style>
		.section-title-column {
			display: flex;
			justify-content: center;
			align-items: flex-start;
			height: 100%;
			min-height: 120px;
			overflow: visible;
			padding-top: 1.25rem;
		}
		.section-title-rotated {
			transform: rotate(90deg);
			transform-origin: center center;
			white-space: nowrap;
			font-size: 1.35rem;
			font-weight: 700;
			line-height: 1;
		}
		</style>
		""",
		unsafe_allow_html=True,
	)
	title_col, content_col = st.columns([1, 24])
	with title_col:
		st.markdown(
			f"<div class='section-title-column'><div class='section-title-rotated'>{title}</div></div>",
			unsafe_allow_html=True,
		)
	return content_col


def initialize_control_state() -> None:
	for key, value in DEFAULT_CONTROLS.items():
		if key not in st.session_state:
			st.session_state[key] = value


def get_current_controls() -> dict:
	initialize_control_state()
	return {key: st.session_state[key] for key in DEFAULT_CONTROLS}


def _source_input_label(source_type: str) -> str:
	if source_type == "Random":
		return "Seed"
	if source_type == "File":
		return "File path"
	return "Binary string (0/1)"


def render_controls() -> dict:
	"""Render the Settings Panel for the currently selected block.

	Looks up the selected block from st.session_state["selected_block_id"].
	If a block is selected, delegates to its render_controls() method.
	If no block is selected, shows a placeholder message.
	Returns the legacy controls dict for backward compatibility with
	main_window.py (which will be replaced in P1-12).
	"""
	from rf_analyzer.chain.manager import ChainManager

	content_col = _begin_section("Settings")
	with content_col:
		selected_id = st.session_state.get("selected_block_id")

		if not selected_id:
			st.markdown("#### ⚙️ Settings")
			st.info("Select a block in the Signal Chain above to configure its settings here.")
		else:
			cm = ChainManager()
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

	return get_current_controls()
