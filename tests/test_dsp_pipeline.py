import time
import unittest

import numpy as np

from rf_analyzer.blocks.fixed.adc_quantizer import ADCQuantizerBlock
from rf_analyzer.blocks.fixed.bit_source import BitSourceBlock
from rf_analyzer.blocks.fixed.channel_awgn import ChannelAWGNBlock
from rf_analyzer.blocks.fixed.iq_modulator import IQModulatorBlock
from rf_analyzer.blocks.impairments.iq_gain_mismatch import IQGainMismatchBlock
from rf_analyzer.blocks.impairments.iq_phase_mismatch import IQPhaseMismatchBlock
from rf_analyzer.blocks.impairments.pa_nonlinearity_simple import PANonlinearitySimpleBlock
from rf_analyzer.blocks.impairments.phase_noise_simple import PhaseNoiseSimpleBlock
from rf_analyzer.blocks.pulse_shaping.rrc_filter import RRCFilterBlock
from rf_analyzer.gui.main_window import _compute_stage_metrics
from rf_analyzer.utils.fft_utils import compute_OBW, compute_SNR, compute_power_spectrum, compute_spectrogram


class TestModulationRoundTrip(unittest.TestCase):
    def test_noiseless_roundtrip_all_modulations(self) -> None:
        bs = BitSourceBlock(seed=42)
        mod = IQModulatorBlock(seed=42)
        for mtype in ("BPSK", "QPSK", "16-QAM", "64-QAM"):
            with self.subTest(modulation=mtype):
                ctx: dict = {}
                bs.process(np.array([], dtype=np.complex128), ctx)
                mod.controls["modulation_type"] = mtype
                mod.controls["samples_per_symbol"] = 4
                r_mod = mod.process(np.array([], dtype=np.complex128), ctx)
                m = _compute_stage_metrics(
                    r_mod.ideal_symbols,
                    r_mod.symbols,
                    ctx["tx_bits"],
                    mtype,
                    spectrum_signal=r_mod.output_signal,
                    sampling_rate_hz=ctx["sampling_rate_hz"],
                )
                self.assertEqual(m["metrics"]["evm_percent"], 0.0)
                self.assertEqual(m["metrics"]["ber"], 0.0)
                self.assertTrue(np.isinf(m["metrics"]["snr_db"]))

    def test_repetitive_bit_pattern_demodulation(self) -> None:
        """Constant/subset bit patterns must not break QAM demodulator scaling."""
        bs = BitSourceBlock(seed=42)
        bs.controls["source_type"] = "binary string"
        bs.controls["source_input"] = "0000"
        mod = IQModulatorBlock(seed=42)
        for mtype in ("BPSK", "QPSK", "16-QAM", "64-QAM"):
            with self.subTest(modulation=mtype):
                ctx: dict = {}
                bs.process(np.array([], dtype=np.complex128), ctx)
                mod.controls["modulation_type"] = mtype
                mod.controls["samples_per_symbol"] = 2
                r_mod = mod.process(np.array([], dtype=np.complex128), ctx)
                m = _compute_stage_metrics(
                    r_mod.ideal_symbols,
                    r_mod.symbols,
                    ctx["tx_bits"],
                    mtype,
                    spectrum_signal=r_mod.output_signal,
                    sampling_rate_hz=ctx["sampling_rate_hz"],
                )
                self.assertEqual(m["metrics"]["ber"], 0.0)

    def test_text_seed_reproducibility(self) -> None:
        bs1 = BitSourceBlock()
        bs1.controls["source_type"] = "Random"
        bs1.controls["source_input"] = "repeatable-seed"
        ctx1: dict = {}
        bs1.process(np.array([], dtype=np.complex128), ctx1)

        bs2 = BitSourceBlock()
        bs2.controls["source_type"] = "Random"
        bs2.controls["source_input"] = "repeatable-seed"
        ctx2: dict = {}
        bs2.process(np.array([], dtype=np.complex128), ctx2)

        np.testing.assert_array_equal(ctx1["tx_bits"], ctx2["tx_bits"])


class TestImpairments(unittest.TestCase):
    def test_pa_polar_rotational_invariance_and_p1db(self) -> None:
        pa = PANonlinearitySimpleBlock()
        pa.controls["pa_1dbcp_dbm"] = 0.0
        pa.controls["am_pm_deg"] = 0.0
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        x = np.exp(1j * angles).astype(np.complex128)
        res = pa.process(x, {"samples_per_symbol": 1})
        mags = np.abs(res.output_signal)
        self.assertAlmostEqual(float(np.ptp(mags)), 0.0, places=12)
        gain_db = 20.0 * np.log10(mags[0])
        self.assertAlmostEqual(float(gain_db), -1.0, places=5)

    def test_iq_gain_and_phase_mismatch(self) -> None:
        sig = np.array([1.0 + 1.0j], dtype=np.complex128)
        ig = IQGainMismatchBlock()
        ig.controls["gain_mismatch_db"] = 6.0
        out_g = ig.process(sig, {"samples_per_symbol": 1}).output_signal
        self.assertAlmostEqual(float(out_g[0].real), 10.0 ** (6.0 / 20.0), places=6)
        self.assertAlmostEqual(float(out_g[0].imag), 1.0, places=6)

        ip = IQPhaseMismatchBlock()
        ip.controls["phase_mismatch_deg"] = 30.0
        out_p = ip.process(sig, {"samples_per_symbol": 1}).output_signal
        self.assertAlmostEqual(float(out_p[0].real), 1.0, places=6)
        self.assertAlmostEqual(
            float(out_p[0].imag),
            np.cos(np.deg2rad(30.0)) + np.sin(np.deg2rad(30.0)),
            places=6,
        )

    def test_phase_noise_preserves_envelope(self) -> None:
        pn = PhaseNoiseSimpleBlock(seed=99)
        pn.controls["phase_noise_deg"] = 5.0
        sig = np.ones(1024, dtype=np.complex128)
        out = pn.process(sig, {"samples_per_symbol": 1}).output_signal
        np.testing.assert_allclose(np.abs(out), 1.0, atol=1e-12)


class TestChannelAndADC(unittest.TestCase):
    def test_adc_sqnr_progression_and_speed(self) -> None:
        rng = np.random.default_rng(7)
        sig = (rng.uniform(-1.0, 1.0, 262144) + 1j * rng.uniform(-1.0, 1.0, 262144)).astype(np.complex128)
        adc = ADCQuantizerBlock()
        adc.controls["full_scale"] = 1.0

        t0 = time.perf_counter()
        adc.controls["adc_bits"] = 12
        q12 = adc.process(sig, {"samples_per_symbol": 1}).output_signal
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 250.0)

        sqnrs = []
        for bits in (4, 8, 12):
            adc.controls["adc_bits"] = bits
            q = adc.process(sig, {"samples_per_symbol": 1}).output_signal
            sqnr = 10.0 * np.log10(np.mean(np.abs(sig) ** 2) / np.mean(np.abs(q - sig) ** 2))
            sqnrs.append(float(sqnr))

        self.assertAlmostEqual(sqnrs[1] - sqnrs[0], 24.08, delta=1.5)
        self.assertAlmostEqual(sqnrs[2] - sqnrs[1], 24.08, delta=1.5)
        self.assertEqual(len(q12), len(sig))

    def test_awgn_empirical_snr(self) -> None:
        ch = ChannelAWGNBlock(seed=123)
        ch.controls["snr_db"] = 20.0
        sig = np.ones(8192, dtype=np.complex128)
        res = ch.process(sig, {"samples_per_symbol": 1})
        noise = res.output_signal - sig
        emp_snr = 10.0 * np.log10(np.mean(np.abs(sig) ** 2) / np.mean(np.abs(noise) ** 2))
        self.assertAlmostEqual(float(emp_snr), 20.0, delta=0.5)


class TestSpectralMetrics(unittest.TestCase):
    def test_compute_obw_positive_and_snr_inf(self) -> None:
        bs = BitSourceBlock(seed=42)
        mod = IQModulatorBlock(seed=42)
        ctx: dict = {}
        bs.process(np.array([], dtype=np.complex128), ctx)
        mod.controls["modulation_type"] = "16-QAM"
        mod.controls["samples_per_symbol"] = 4
        r_mod = mod.process(np.array([], dtype=np.complex128), ctx)
        obw = compute_OBW(r_mod.output_signal, sampling_rate=ctx["sampling_rate_hz"])
        self.assertGreater(obw, 0.0)
        self.assertTrue(np.isinf(compute_SNR(r_mod.output_signal, r_mod.output_signal)))

    def test_spectrogram_short_signal_guard(self) -> None:
        freqs, times, spec = compute_spectrogram(np.ones(8, dtype=np.complex128), 1e6, 32, 16)
        self.assertEqual(len(freqs), 0)
        self.assertEqual(len(times), 0)
        self.assertEqual(spec.size, 0)

    def test_rrc_pulse_shaping_zero_isi_obw_and_matched_awgn(self) -> None:
        bs = BitSourceBlock(seed=42)
        mod = IQModulatorBlock(seed=42)
        rrc = RRCFilterBlock(seed=42)
        ch = ChannelAWGNBlock(seed=42)

        ctx: dict = {}
        bs.process(np.array([], dtype=np.complex128), ctx)
        mod.controls["modulation_type"] = "16-QAM"
        mod.controls["samples_per_symbol"] = 8
        r_mod = mod.process(np.array([], dtype=np.complex128), ctx)

        rrc.controls["rolloff"] = 0.35
        rrc.controls["span_symbols"] = 12
        r_rrc = rrc.process(r_mod.output_signal, ctx)

        # Interior symbols (excluding filter edge transient) should have very low ISI (<1% EVM)
        m_rrc = _compute_stage_metrics(
            r_rrc.ideal_symbols[12:-12],
            r_rrc.symbols[12:-12],
            ctx["tx_bits"][48:-48],
            "16-QAM",
            spectrum_signal=r_rrc.output_signal,
            sampling_rate_hz=ctx["sampling_rate_hz"],
            symbol_rate_hz=ctx["symbol_rate_hz"],
        )
        self.assertLess(m_rrc["metrics"]["evm_percent"], 1.0)
        self.assertEqual(m_rrc["metrics"]["ber"], 0.0)

        # RRC OBW (~1.35 MHz) must be dramatically tighter than rectangular (~6+ MHz at sps=8)
        obw_rect = compute_OBW(r_mod.output_signal, ctx["sampling_rate_hz"])
        obw_rrc = compute_OBW(r_rrc.output_signal, ctx["sampling_rate_hz"])
        self.assertLess(obw_rrc, 1.5e6)
        self.assertLess(obw_rrc, obw_rect * 0.5)

        # AWGN at 20 dB Es/N0 with matched filter should yield ~10% EVM (~20 dB MER)
        ch.controls["snr_db"] = 20.0
        r_ch = ch.process(r_rrc.output_signal, ctx)
        m_ch = _compute_stage_metrics(
            r_ch.ideal_symbols[12:-12],
            r_ch.symbols[12:-12],
            ctx["tx_bits"][48:-48],
            "16-QAM",
            spectrum_signal=r_ch.output_signal,
            sampling_rate_hz=ctx["sampling_rate_hz"],
            symbol_rate_hz=ctx["symbol_rate_hz"],
        )
        self.assertAlmostEqual(m_ch["metrics"]["mer_db"], 20.0, delta=1.2)

    def test_acpr_invariant_to_sps_and_psd_parseval(self) -> None:
        bs = BitSourceBlock(seed=42)
        mod = IQModulatorBlock(seed=42)
        rrc = RRCFilterBlock(seed=42)
        acprs = []
        for sps in (4, 8):
            ctx: dict = {}
            bs.process(np.array([], dtype=np.complex128), ctx)
            mod.controls["modulation_type"] = "16-QAM"
            mod.controls["samples_per_symbol"] = sps
            r_mod = mod.process(np.array([], dtype=np.complex128), ctx)
            r_rrc = rrc.process(r_mod.output_signal, ctx)
            m = _compute_stage_metrics(
                r_rrc.ideal_symbols,
                r_rrc.symbols,
                ctx["tx_bits"],
                "16-QAM",
                spectrum_signal=r_rrc.output_signal,
                sampling_rate_hz=ctx["sampling_rate_hz"],
                symbol_rate_hz=ctx["symbol_rate_hz"],
            )
            acprs.append(m["acpr_db"])
            # Parseval check: integral of PSD (W/Hz) * df ~= mean(|x|^2)
            freqs, psd = compute_power_spectrum(r_rrc.output_signal, ctx["sampling_rate_hz"])
            df = float(freqs[1] - freqs[0])
            total_pwr = float(np.sum(psd) * df)
            time_pwr = float(np.mean(np.abs(r_rrc.output_signal) ** 2))
            self.assertAlmostEqual(total_pwr, time_pwr, delta=0.15)
        self.assertAlmostEqual(acprs[0], acprs[1], delta=2.0)

    def test_wiener_phase_noise_model(self) -> None:
        pn = PhaseNoiseSimpleBlock(seed=77)
        pn.controls["model"] = "Wiener (1/f^2)"
        pn.controls["phase_noise_deg"] = 3.0
        sig = np.ones(2048, dtype=np.complex128)
        out = pn.process(sig, {"samples_per_symbol": 8}).output_signal
        np.testing.assert_allclose(np.abs(out), 1.0, atol=1e-12)
        # Adjacent phase increments should be correlated (smooth random walk)
        phases = np.unwrap(np.angle(out))
        self.assertGreater(float(np.std(phases)), float(np.std(np.diff(phases))))


class TestArchitectureAndState(unittest.TestCase):
    def test_package_init_has_no_bootstrap_side_effects(self) -> None:
        import rf_analyzer
        self.assertFalse(hasattr(rf_analyzer, "_bootstrap_blocks"))

    def test_disambiguate_duplicate_block_names(self) -> None:
        from rf_analyzer.gui.chain_panel import disambiguate_block_names
        b1 = IQGainMismatchBlock(instance_id="id-1")
        b2 = IQGainMismatchBlock(instance_id="id-2")
        b3 = PANonlinearitySimpleBlock(instance_id="id-3")
        labels = disambiguate_block_names([b1, b2, b3])
        self.assertEqual(labels["id-1"], "IQ Gain Mismatch #1")
        self.assertEqual(labels["id-2"], "IQ Gain Mismatch #2")
        self.assertEqual(labels["id-3"], "PA Nonlinearity (Simple)")

    def test_plots_panel_downsampling_autoscale_and_unique_ideal(self) -> None:
        from rf_analyzer.gui.plots_panel import (
            _downsample_spectrum,
            _get_spectrum_y_range,
            _render_constellation_figure,
        )
        freqs = np.linspace(-4e6, 4e6, 20000)
        psd_db = -40.0 * np.ones_like(freqs)
        psd_db[10000] = 5.0
        f_ds, p_ds = _downsample_spectrum(freqs, psd_db, max_points=2048)
        self.assertLessEqual(len(f_ds), 2048)
        self.assertAlmostEqual(float(np.max(p_ds)), 5.0, places=6)

        y_min, y_max = _get_spectrum_y_range(p_ds)
        self.assertGreater(y_max, 5.0)
        self.assertLess(y_min, -40.0)

        ideal = np.tile(np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]), 256)
        fig = _render_constellation_figure(
            {"symbols": ideal * 2.0, "ideal_symbols": ideal},
            show_ideal=True,
        )
        # Ideal trace must be deduplicated to 4 unique constellation points
        self.assertEqual(len(fig.data[1].x), 4)
        # Auto-scaled range must accommodate 2.0x symbols without clipping
        self.assertGreater(fig.layout.xaxis.range[1], 2.0)


if __name__ == "__main__":
    unittest.main()
