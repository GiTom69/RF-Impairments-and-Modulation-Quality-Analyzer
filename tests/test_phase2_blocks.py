import unittest

import numpy as np

from rf_analyzer.blocks.fixed.bit_source import BitSourceBlock
from rf_analyzer.blocks.fixed.iq_modulator import IQModulatorBlock
from rf_analyzer.blocks.impairments.noise_figure import NoiseFigureBlock
from rf_analyzer.blocks.impairments.pa_nonlinearity_advanced import (
    PA_MODELS,
    PANonlinearityAdvancedBlock,
    evaluate_am_am,
)
from rf_analyzer.blocks.impairments.phase_noise_advanced import PhaseNoiseAdvancedBlock
from rf_analyzer.blocks.pulse_shaping.matched_filter import MatchedFilterBlock
from rf_analyzer.blocks.pulse_shaping.pulse_shape import PULSE_FILTERS, PulseShapeBlock
from rf_analyzer.engine import PipelineEngine, compute_stage_metrics


class TestPhase2Blocks(unittest.TestCase):
    def test_p2_01_phase_noise_advanced_preserves_envelope_and_responds_to_profile(self) -> None:
        sig = np.ones(4096, dtype=np.complex128)
        ctx = {"sampling_rate_hz": 8e6, "samples_per_symbol": 8}

        pn_quiet = PhaseNoiseAdvancedBlock(seed=101)
        for k in ("pn_10hz", "pn_100hz", "pn_1khz", "pn_10khz", "pn_100khz", "pn_1mhz"):
            pn_quiet.controls[k] = -140.0
        out_quiet = pn_quiet.process(sig, ctx).output_signal

        pn_loud = PhaseNoiseAdvancedBlock(seed=101)
        for k in ("pn_10hz", "pn_100hz", "pn_1khz", "pn_10khz", "pn_100khz", "pn_1mhz"):
            pn_loud.controls[k] = -70.0
        out_loud = pn_loud.process(sig, ctx).output_signal

        np.testing.assert_allclose(np.abs(out_loud), 1.0, atol=1e-12)
        std_quiet = float(np.std(np.angle(out_quiet)))
        std_loud = float(np.std(np.angle(out_loud)))
        self.assertGreater(std_loud, std_quiet * 50.0)

    def test_p2_02_pa_advanced_all_6_models_and_rotational_invariance(self) -> None:
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        x = (1.5 * np.exp(1j * angles)).astype(np.complex128)
        for model in PA_MODELS:
            with self.subTest(model=model):
                pa = PANonlinearityAdvancedBlock()
                pa.controls["model"] = model
                pa.controls["gain_db"] = 0.0
                pa.controls["sat_level"] = 1.0
                pa.controls["smoothness_p"] = 2.0
                pa.controls["ip3_db"] = 8.0
                pa.controls["p1db_db"] = 0.0
                y = pa.process(x, {"samples_per_symbol": 1}).output_signal
                # Every polar AM-AM model must be rotationally invariant
                self.assertAlmostEqual(float(np.ptp(np.abs(y))), 0.0, places=11)

        # Verify analytical Gain Compression hit at P1dB = 0 dBr (r=1.0 -> -1.0 dB gain)
        y_1db = evaluate_am_am(np.array([1.0]), model="Gain Compression", gain_db=0.0, p1db_db=0.0)[0]
        self.assertAlmostEqual(float(20.0 * np.log10(y_1db)), -1.0, places=5)

    def test_p2_03_noise_figure_zero_at_0db_and_monotone(self) -> None:
        sig = np.ones(4096, dtype=np.complex128)
        ctx = {"tx_signal_power": 1.0, "samples_per_symbol": 1}

        nf = NoiseFigureBlock(seed=55)
        nf.controls["nf_db"] = 0.0
        out0 = nf.process(sig, ctx).output_signal
        np.testing.assert_array_equal(out0, sig)

        nf.controls["nf_db"] = 3.0
        out3 = nf.process(sig, ctx).output_signal
        pwr3 = float(np.mean(np.abs(out3 - sig) ** 2))

        nf.controls["nf_db"] = 10.0
        out10 = nf.process(sig, ctx).output_signal
        pwr10 = float(np.mean(np.abs(out10 - sig) ** 2))

        self.assertGreater(pwr3, 0.0)
        self.assertGreater(pwr10, pwr3 * 5.0)

    def test_p2_04_and_05_pulse_shape_and_matched_filter_rrc_isi_free(self) -> None:
        bs = BitSourceBlock(seed=42)
        mod = IQModulatorBlock(seed=42)
        ps = PulseShapeBlock(seed=42)
        mf = MatchedFilterBlock(seed=42)

        # Verify all 5 filter types execute cleanly
        for ftype in PULSE_FILTERS:
            with self.subTest(filter_type=ftype):
                ctx: dict = {}
                bs.process(np.array([], dtype=np.complex128), ctx)
                mod.controls["modulation_type"] = "16-QAM"
                mod.controls["samples_per_symbol"] = 8
                r_mod = mod.process(np.array([], dtype=np.complex128), ctx)
                ps.controls["filter_type"] = ftype
                ps.controls["rolloff"] = 0.35
                ps.controls["span_symbols"] = 10
                r_ps = ps.process(r_mod.output_signal, ctx)
                self.assertEqual(len(r_ps.output_signal), len(r_mod.output_signal))

        # Verify RRC Pulse Shape -> RRC Matched Filter produces ISI-free reception (<1% EVM, 0 BER)
        ctx = {}
        bs.process(np.array([], dtype=np.complex128), ctx)
        mod.controls["modulation_type"] = "16-QAM"
        mod.controls["samples_per_symbol"] = 8
        r_mod = mod.process(np.array([], dtype=np.complex128), ctx)

        ps.controls["filter_type"] = "Root Raised Cosine"
        ps.controls["rolloff"] = 0.35
        ps.controls["span_symbols"] = 12
        r_ps = ps.process(r_mod.output_signal, ctx)

        mf.controls["filter_type"] = "Root Raised Cosine"
        mf.controls["rolloff"] = 0.35
        mf.controls["span_symbols"] = 12
        r_mf = mf.process(r_ps.output_signal, ctx)

        self.assertNotIn("rrc_taps", ctx)
        m = compute_stage_metrics(
            r_mf.ideal_symbols[12:-12],
            r_mf.symbols[12:-12],
            ctx["tx_bits"][48:-48],
            "16-QAM",
            spectrum_signal=r_mf.output_signal,
            sampling_rate_hz=ctx["sampling_rate_hz"],
            symbol_rate_hz=ctx["symbol_rate_hz"],
        )
        self.assertLess(m["metrics"]["evm_percent"], 1.0)
        self.assertEqual(m["metrics"]["ber"], 0.0)

    def test_p2_06_engine_end_to_end_cascade_and_previews(self) -> None:
        eng = PipelineEngine()
        ps_id = eng.add_block("pulse_shape")
        pa_id = eng.add_block("pa_nonlinearity_advanced")
        pn_id = eng.add_block("phase_noise_advanced")
        nf_id = eng.add_block("noise_figure")
        mf_id = eng.add_block("matched_filter")

        eng.set_param(nf_id, "nf_db", 4.0)
        eng.selected_block_id = pn_id
        s_pn = eng.run()
        self.assertEqual(s_pn["errors"], [])
        self.assertEqual(s_pn["selected_preview"]["kind"], "ssb_profile")
        self.assertEqual(len(s_pn["selected_preview"]["decades"]), 6)

        eng.selected_block_id = pa_id
        s_pa = eng.run()
        self.assertEqual(s_pa["selected_preview"]["kind"], "am_am")

        eng.selected_block_id = ps_id
        s_ps = eng.run()
        self.assertEqual(s_ps["selected_preview"]["kind"], "impulse")
        self.assertEqual(len(s_ps["chain"]), 9)
        self.assertIn(mf_id, [b["instance_id"] for b in s_ps["chain"]])


if __name__ == "__main__":
    unittest.main()
