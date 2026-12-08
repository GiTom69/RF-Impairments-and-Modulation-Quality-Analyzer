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
from rf_analyzer.gui.main_window import _compute_stage_metrics
from rf_analyzer.utils.fft_utils import compute_OBW, compute_SNR, compute_spectrogram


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


if __name__ == "__main__":
    unittest.main()
