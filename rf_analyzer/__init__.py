"""
rf_analyzer package initializer.

Creates the blocks/ and chain/ directory structure on first import so that
subsequent imports of rf_analyzer.blocks.* work correctly even before the user
has manually run create_blocks.py.
"""
from __future__ import annotations

import os
import textwrap

_ROOT = os.path.dirname(os.path.abspath(__file__))

_BASE_PY = textwrap.dedent("""\
    from __future__ import annotations

    import abc
    import uuid
    from dataclasses import dataclass, field
    from typing import Any

    import numpy as np


    @dataclass
    class BlockResult:
        \"\"\"Result produced by a ProcessingBlock after processing a signal.\"\"\"
        output_signal: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
        symbols: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
        ideal_symbols: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
        freqs: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
        psd_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
        metrics: dict[str, Any] = field(default_factory=dict)


    class ProcessingBlock(abc.ABC):
        \"\"\"Abstract base class for all signal processing blocks in the chain.\"\"\"

        block_type: str = ""
        display_name: str = ""
        bank_category: str = ""

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            self.instance_id: str = instance_id if instance_id is not None else str(uuid.uuid4())
            self.seed: int = seed
            self.controls: dict[str, Any] = {}
            self.viz_enabled: dict[str, bool] = {
                "spectrum": False,
                "constellation": False,
                "metrics": False,
            }

        @abc.abstractmethod
        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> "BlockResult":
            \"\"\"Process the input signal and return a BlockResult.

            Args:
                input_signal: Complex128 numpy array of the input signal.
                context: Shared context dict (e.g., ideal_symbols, bits, sample_rate).

            Returns:
                BlockResult containing the processed signal and computed metrics.
            \"\"\"

        @abc.abstractmethod
        def render_controls(self) -> None:
            \"\"\"Render Streamlit controls for this block.

            All widget keys must be prefixed with self.instance_id to ensure
            uniqueness across multiple instances of the same block type.
            \"\"\"
""")

_REGISTRY_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from rf_analyzer.blocks.base import ProcessingBlock

    # Maps block_type string -> ProcessingBlock subclass.
    # Each block module registers itself here on import.
    BLOCK_REGISTRY: dict[str, type["ProcessingBlock"]] = {}
""")

_PA_NONLINEARITY_SIMPLE_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    class PANonlinearitySimpleBlock(ProcessingBlock):
        \"\"\"Applies soft saturation PA nonlinearity via tanh model.

        compression = 10^(pa_1dbcp_dbm / 20)
        out_real = compression * tanh(in_real / compression)
        out_imag = compression * tanh(in_imag / compression)
        \"\"\"

        block_type: str = "pa_nonlinearity_simple"
        display_name: str = "PA Nonlinearity (Simple)"
        bank_category: str = "RF Impairments"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"pa_1dbcp_dbm": 0}

        # ------------------------------------------------------------------
        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            key = f"{self.instance_id}_pa_1dbcp_dbm"
            p1dbcp_dbm = float(st.session_state.get(key, self.controls.get("pa_1dbcp_dbm", 0)))

            compression = 10.0 ** (p1dbcp_dbm / 20.0)
            if compression <= 0:
                compression = 1e-9
            soft_real = compression * np.tanh(input_signal.real / compression)
            soft_imag = compression * np.tanh(input_signal.imag / compression)
            output = (soft_real + 1j * soft_imag).astype(np.complex128)

            return BlockResult(
                output_signal=output,
                symbols=context.get("symbols", np.array([], dtype=np.complex128)),
                ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                freqs=context.get("freqs", np.array([], dtype=np.float64)),
                psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
                metrics={},
            )

        # ------------------------------------------------------------------
        def render_controls(self) -> None:
            key = f"{self.instance_id}_pa_1dbcp_dbm"
            if key not in st.session_state:
                st.session_state[key] = self.controls.get("pa_1dbcp_dbm", 0)
            st.slider(
                "PA 1dB Compression Point (dBm)",
                min_value=-10,
                max_value=10,
                step=1,
                key=key,
            )


    BLOCK_REGISTRY["pa_nonlinearity_simple"] = PANonlinearitySimpleBlock
""")

_PHASE_NOISE_SIMPLE_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    class PhaseNoiseSimpleBlock(ProcessingBlock):
        \"\"\"Applies simple phase noise: signal * exp(j * N(0, sigma^2)).

        The RNG is seeded per-instance for reproducibility.
        \"\"\"

        block_type: str = "phase_noise_simple"
        display_name: str = "Phase Noise (Simple)"
        bank_category: str = "RF Impairments"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"phase_noise_deg": 0, "seed": seed}

        # ------------------------------------------------------------------
        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            deg_key = f"{self.instance_id}_phase_noise_deg"
            seed_key = f"{self.instance_id}_seed"

            phase_deg = float(st.session_state.get(deg_key, self.controls.get("phase_noise_deg", 0)))
            seed_val = int(st.session_state.get(seed_key, self.controls.get("seed", 1234)))

            if phase_deg <= 0:
                output = input_signal.astype(np.complex128)
            else:
                sigma = np.deg2rad(phase_deg)
                rng = np.random.default_rng(seed_val)
                noise_phase = rng.normal(0.0, sigma, size=len(input_signal))
                output = (input_signal * np.exp(1j * noise_phase)).astype(np.complex128)

            return BlockResult(
                output_signal=output,
                symbols=context.get("symbols", np.array([], dtype=np.complex128)),
                ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                freqs=context.get("freqs", np.array([], dtype=np.float64)),
                psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
                metrics={},
            )

        # ------------------------------------------------------------------
        def render_controls(self) -> None:
            deg_key = f"{self.instance_id}_phase_noise_deg"
            seed_key = f"{self.instance_id}_seed"

            if deg_key not in st.session_state:
                st.session_state[deg_key] = self.controls.get("phase_noise_deg", 0)
            if seed_key not in st.session_state:
                st.session_state[seed_key] = self.controls.get("seed", 1234)

            st.slider(
                "Phase Noise (deg)",
                min_value=0,
                max_value=90,
                step=1,
                key=deg_key,
            )
            st.number_input(
                "Seed",
                min_value=0,
                max_value=2**31 - 1,
                step=1,
                key=seed_key,
            )


    BLOCK_REGISTRY["phase_noise_simple"] = PhaseNoiseSimpleBlock
""")

_IQ_PHASE_MISMATCH_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    class IQPhaseMismatchBlock(ProcessingBlock):
        \"\"\"Applies IQ phase mismatch: Q' = Q*cos(phi) + I*sin(phi), I unchanged.\"\"\"

        block_type: str = "iq_phase_mismatch"
        display_name: str = "IQ Phase Mismatch"
        bank_category: str = "RF Impairments"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"phase_mismatch_deg": 0}

        # ------------------------------------------------------------------
        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            key = f"{self.instance_id}_phase_mismatch_deg"
            phase_deg = float(st.session_state.get(key, self.controls.get("phase_mismatch_deg", 0)))

            phi = np.deg2rad(phase_deg)
            i_out = input_signal.real
            q_out = input_signal.imag * np.cos(phi) + input_signal.real * np.sin(phi)
            output = (i_out + 1j * q_out).astype(np.complex128)

            return BlockResult(
                output_signal=output,
                symbols=context.get("symbols", np.array([], dtype=np.complex128)),
                ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                freqs=context.get("freqs", np.array([], dtype=np.float64)),
                psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
                metrics={},
            )

        # ------------------------------------------------------------------
        def render_controls(self) -> None:
            key = f"{self.instance_id}_phase_mismatch_deg"
            if key not in st.session_state:
                st.session_state[key] = self.controls.get("phase_mismatch_deg", 0)
            st.slider(
                "Phase Mismatch (deg)",
                min_value=0,
                max_value=90,
                step=1,
                key=key,
            )


    BLOCK_REGISTRY["iq_phase_mismatch"] = IQPhaseMismatchBlock
""")

_IQ_GAIN_MISMATCH_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    class IQGainMismatchBlock(ProcessingBlock):
        \"\"\"Applies I-channel gain mismatch: I' = I * 10^(gain_db/20).\"\"\"

        block_type: str = "iq_gain_mismatch"
        display_name: str = "IQ Gain Mismatch"
        bank_category: str = "RF Impairments"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"gain_mismatch_db": 0}

        # ------------------------------------------------------------------
        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            key = f"{self.instance_id}_gain_mismatch_db"
            gain_db = float(st.session_state.get(key, self.controls.get("gain_mismatch_db", 0)))

            gain_lin = 10.0 ** (gain_db / 20.0)
            i_out = input_signal.real * gain_lin
            q_out = input_signal.imag
            output = (i_out + 1j * q_out).astype(np.complex128)

            return BlockResult(
                output_signal=output,
                symbols=context.get("symbols", np.array([], dtype=np.complex128)),
                ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                freqs=context.get("freqs", np.array([], dtype=np.float64)),
                psd_db=context.get("psd_db", np.array([], dtype=np.float64)),
                metrics={},
            )

        # ------------------------------------------------------------------
        def render_controls(self) -> None:
            key = f"{self.instance_id}_gain_mismatch_db"
            if key not in st.session_state:
                st.session_state[key] = self.controls.get("gain_mismatch_db", 0)
            st.slider(
                "Gain Mismatch (dB)",
                min_value=-10,
                max_value=10,
                step=1,
                key=key,
            )


    BLOCK_REGISTRY["iq_gain_mismatch"] = IQGainMismatchBlock
""")


_BIT_SOURCE_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    def _parse_source_bits(source_type: str, source_input: str, count: int = 4096) -> np.ndarray:
        if source_type == "Random":
            seed = None
            text = source_input.strip()
            if text:
                try:
                    seed = int(text)
                except ValueError:
                    seed = abs(hash(text)) % (2**32)
            rng = np.random.default_rng(seed)
            return rng.integers(0, 2, size=count, dtype=np.uint8)
        if source_type == "File":
            try:
                with open(source_input, "r", encoding="utf-8") as fh:
                    text = fh.read()
            except OSError:
                return np.zeros(count, dtype=np.uint8)
            filtered = [c for c in text if c in ("0", "1")]
            if not filtered:
                return np.zeros(count, dtype=np.uint8)
            bits = np.array([int(c) for c in filtered], dtype=np.uint8)
            if len(bits) >= count:
                return bits[:count]
            return np.tile(bits, int(np.ceil(count / len(bits))))[:count]
        filtered = [c for c in source_input if c in ("0", "1")]
        if not filtered:
            return np.zeros(count, dtype=np.uint8)
        bits = np.array([int(c) for c in filtered], dtype=np.uint8)
        return np.tile(bits, int(np.ceil(count / len(bits))))[:count]


    class BitSourceBlock(ProcessingBlock):
        \"\"\"Generates or loads source bits for the signal processing chain.\"\"\"

        block_type: str = "bit_source"
        display_name: str = "Bit Source"
        bank_category: str = "fixed"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"source_type": "Random", "source_input": "12345"}

        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            source_type_key = f"{self.instance_id}_source_type"
            source_input_key = f"{self.instance_id}_source_input"
            source_type = st.session_state.get(source_type_key, self.controls.get("source_type", "Random"))
            source_input = str(st.session_state.get(source_input_key, self.controls.get("source_input", "12345")))

            tx_bits = _parse_source_bits(source_type, source_input, count=4096)
            context["tx_bits"] = tx_bits

            return BlockResult(
                output_signal=np.array([], dtype=np.complex128),
                symbols=np.array([], dtype=np.complex128),
                ideal_symbols=np.array([], dtype=np.complex128),
                freqs=np.array([], dtype=np.float64),
                psd_db=np.array([], dtype=np.float64),
                metrics={},
            )

        def render_controls(self) -> None:
            source_type_key = f"{self.instance_id}_source_type"
            source_input_key = f"{self.instance_id}_source_input"
            if source_type_key not in st.session_state:
                st.session_state[source_type_key] = self.controls.get("source_type", "Random")
            if source_input_key not in st.session_state:
                st.session_state[source_input_key] = self.controls.get("source_input", "12345")
            st.selectbox("Source Type", ["Random", "File", "binary string"], key=source_type_key)
            current_type = st.session_state.get(source_type_key, "Random")
            if current_type == "Random":
                label = "Seed"
            elif current_type == "File":
                label = "File path"
            else:
                label = "Binary string (0/1)"
            st.text_input(label, key=source_input_key)


    BLOCK_REGISTRY["bit_source"] = BitSourceBlock
""")

_IQ_MODULATOR_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    def _gray_code(value: int) -> int:
        return value ^ (value >> 1)


    def _bits_per_symbol(modulation_type: str) -> int:
        return {"BPSK": 1, "QPSK": 2, "16-QAM": 4, "64-QAM": 6}[modulation_type]


    def _int_to_bits(value: int, width: int) -> np.ndarray:
        return np.array([(value >> bit) & 1 for bit in range(width - 1, -1, -1)], dtype=np.uint8)


    def _bits_to_int(bits: np.ndarray) -> int:
        result = 0
        for bit in bits:
            result = (result << 1) | int(bit)
        return result


    def _pam_levels(bits_axis: np.ndarray, bits_per_axis: int) -> float:
        max_level = 2**bits_per_axis - 1
        binary = _bits_to_int(bits_axis)
        gray = _gray_code(binary)
        return float(2 * gray - max_level)


    def _generate_symbols(bits: np.ndarray, modulation_type: str) -> tuple[np.ndarray, np.ndarray]:
        bps = _bits_per_symbol(modulation_type)
        padding = (-len(bits)) % bps
        if padding:
            bits = np.pad(bits, (0, padding), mode="constant")
        groups = bits.reshape(-1, bps)

        if modulation_type == "BPSK":
            symbols = (2 * groups[:, 0] - 1).astype(float).astype(np.complex128)
            return symbols, bits

        if modulation_type == "QPSK":
            i = 2 * groups[:, 0] - 1
            q = 2 * groups[:, 1] - 1
            symbols = (i + 1j * q) / np.sqrt(2)
            return symbols.astype(np.complex128), bits

        bits_per_axis = bps // 2
        levels = np.array([
            _pam_levels(group[:bits_per_axis], bits_per_axis)
            + 1j * _pam_levels(group[bits_per_axis:], bits_per_axis)
            for group in groups
        ])
        avg_energy = np.mean(np.abs(levels) ** 2)
        return (levels / np.sqrt(avg_energy)).astype(np.complex128), bits


    class IQModulatorBlock(ProcessingBlock):
        \"\"\"Generates IQ symbols from source bits and upsamples into a waveform.\"\"\"

        block_type: str = "iq_modulator"
        display_name: str = "IQ Modulator"
        bank_category: str = "fixed"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"modulation_type": "16-QAM", "samples_per_symbol": 8}

        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            mod_key = f"{self.instance_id}_modulation_type"
            sps_key = f"{self.instance_id}_samples_per_symbol"
            modulation_type = st.session_state.get(mod_key, self.controls.get("modulation_type", "16-QAM"))
            samples_per_symbol = max(int(st.session_state.get(sps_key, self.controls.get("samples_per_symbol", 8))), 1)

            tx_bits = context.get("tx_bits", np.zeros(4096, dtype=np.uint8))
            tx_symbols, padded_bits = _generate_symbols(tx_bits, modulation_type)
            iq_waveform = np.repeat(tx_symbols.astype(np.complex128), samples_per_symbol)
            sampling_rate_hz = 1e6 * samples_per_symbol

            context["tx_symbols"] = tx_symbols
            context["padded_bits"] = padded_bits
            context["ideal_symbols"] = tx_symbols
            context["modulation_type"] = modulation_type
            context["samples_per_symbol"] = samples_per_symbol
            context["sampling_rate_hz"] = sampling_rate_hz

            return BlockResult(
                output_signal=iq_waveform,
                symbols=tx_symbols,
                ideal_symbols=tx_symbols,
                freqs=np.array([], dtype=np.float64),
                psd_db=np.array([], dtype=np.float64),
                metrics={},
            )

        def render_controls(self) -> None:
            mod_key = f"{self.instance_id}_modulation_type"
            sps_key = f"{self.instance_id}_samples_per_symbol"
            if mod_key not in st.session_state:
                st.session_state[mod_key] = self.controls.get("modulation_type", "16-QAM")
            if sps_key not in st.session_state:
                st.session_state[sps_key] = self.controls.get("samples_per_symbol", 8)
            st.selectbox("Modulation Type", ["BPSK", "QPSK", "16-QAM", "64-QAM"], key=mod_key)
            st.slider("Samples per Symbol", min_value=1, max_value=64, step=1, key=sps_key)


    BLOCK_REGISTRY["iq_modulator"] = IQModulatorBlock
""")

_CHANNEL_AWGN_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    class ChannelAWGNBlock(ProcessingBlock):
        \"\"\"Adds AWGN channel noise to the signal.\"\"\"

        block_type: str = "channel_awgn"
        display_name: str = "Channel (AWGN)"
        bank_category: str = "fixed"

        def __init__(self, instance_id: str | None = None, seed: int = 5678) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"snr_db": 20}

        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            snr_key = f"{self.instance_id}_snr_db"
            snr_db = float(st.session_state.get(snr_key, self.controls.get("snr_db", 20)))

            rng = np.random.default_rng(int(self.seed))
            signal_power = np.mean(np.abs(input_signal) ** 2) if input_signal.size else 0.0
            if signal_power <= 0:
                output = input_signal.astype(np.complex128)
            else:
                noise_power = signal_power / (10.0 ** (snr_db / 10.0))
                n = len(input_signal)
                noise = (rng.normal(0, np.sqrt(noise_power / 2), n)
                         + 1j * rng.normal(0, np.sqrt(noise_power / 2), n))
                output = (input_signal + noise).astype(np.complex128)

            return BlockResult(
                output_signal=output,
                symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                freqs=np.array([], dtype=np.float64),
                psd_db=np.array([], dtype=np.float64),
                metrics={},
            )

        def render_controls(self) -> None:
            snr_key = f"{self.instance_id}_snr_db"
            if snr_key not in st.session_state:
                st.session_state[snr_key] = self.controls.get("snr_db", 20)
            st.slider("SNR (dB)", min_value=-10, max_value=40, step=1, key=snr_key)


    BLOCK_REGISTRY["channel_awgn"] = ChannelAWGNBlock
""")

_ADC_QUANTIZER_PY = textwrap.dedent("""\
    from __future__ import annotations

    from typing import Any

    import numpy as np
    import streamlit as st

    from rf_analyzer.blocks.base import BlockResult, ProcessingBlock
    from rf_analyzer.blocks.registry import BLOCK_REGISTRY


    def _calculate_enob(sr: float, n_bits: int) -> float:
        return n_bits - np.log2(sr / (sr / 2))


    def _quantize(sample: float, sr: float, n_bits: int) -> float:
        clipped = np.clip(sample, -1.0, 1.0)
        q_step = 2.0 ** (1 - _calculate_enob(sr, n_bits))
        return float(np.round(clipped / q_step) * q_step)


    class ADCQuantizerBlock(ProcessingBlock):
        \"\"\"Quantizes the complex signal to a fixed number of ADC bits.\"\"\"

        block_type: str = "adc_quantizer"
        display_name: str = "ADC Quantizer"
        bank_category: str = "fixed"

        def __init__(self, instance_id: str | None = None, seed: int = 1234) -> None:
            super().__init__(instance_id=instance_id, seed=seed)
            self.controls = {"adc_bits": 12}

        def process(self, input_signal: np.ndarray, context: dict[str, Any]) -> BlockResult:
            bits_key = f"{self.instance_id}_adc_bits"
            adc_bits = int(st.session_state.get(bits_key, self.controls.get("adc_bits", 12)))
            sampling_rate_hz = float(context.get("sampling_rate_hz", 1e6))

            real_q = np.array([_quantize(float(v), sampling_rate_hz, adc_bits) for v in input_signal.real])
            imag_q = np.array([_quantize(float(v), sampling_rate_hz, adc_bits) for v in input_signal.imag])
            output = (real_q + 1j * imag_q).astype(np.complex128)

            return BlockResult(
                output_signal=output,
                symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                ideal_symbols=context.get("ideal_symbols", np.array([], dtype=np.complex128)),
                freqs=np.array([], dtype=np.float64),
                psd_db=np.array([], dtype=np.float64),
                metrics={},
            )

        def render_controls(self) -> None:
            bits_key = f"{self.instance_id}_adc_bits"
            if bits_key not in st.session_state:
                st.session_state[bits_key] = self.controls.get("adc_bits", 12)
            st.slider("Number of bits", min_value=4, max_value=32, step=1, key=bits_key)


    BLOCK_REGISTRY["adc_quantizer"] = ADCQuantizerBlock
""")


_CHAIN_MANAGER_PY = textwrap.dedent("""\
    from __future__ import annotations

    import importlib
    import sys
    import uuid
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
        "rf_analyzer.blocks.impairments.iq_gain_mismatch",
        "rf_analyzer.blocks.impairments.iq_phase_mismatch",
        "rf_analyzer.blocks.impairments.phase_noise_simple",
        "rf_analyzer.blocks.impairments.pa_nonlinearity_simple",
    ]


    def _ensure_blocks_imported() -> None:
        \"\"\"Import all block modules to trigger their self-registration in BLOCK_REGISTRY.\"\"\"
        for mod_name in _BLOCK_MODULES:
            if mod_name not in sys.modules:
                importlib.import_module(mod_name)


    class ChainManager:
        \"\"\"Manages the ordered block pipeline for the RF signal processing chain.

        Fixed chain structure: [BitSource, IQModulator, *configurable*, ChannelAWGN, ADCQuantizer]

        Fixed anchor blocks are always present and cannot be removed or reordered.
        Configurable blocks occupy the middle zone and support add/remove/reorder.

        Chain state is persisted in st.session_state so it survives Streamlit reruns.
        Multiple instances of the same block type are allowed via unique instance_ids.
        \"\"\"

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
            \"\"\"Instantiate a ProcessingBlock from the registry with the given instance_id.\"\"\"
            cls = BLOCK_REGISTRY.get(block_type)
            if cls is None:
                raise ValueError(f"Unknown block type: {block_type!r}")
            return cls(instance_id=instance_id)

        # ------------------------------------------------------------------
        def get_chain(self) -> list[ProcessingBlock]:
            \"\"\"Return the full ordered chain: fixed_front + configurable + fixed_back.\"\"\"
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
            \"\"\"Add a new configurable block instance to the chain.

            Args:
                block_type: Must be a non-fixed block type registered in BLOCK_REGISTRY.
                position: Index within the configurable zone; appends at end if None.

            Returns:
                The new unique instance_id string.
            \"\"\"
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
            \"\"\"Remove a configurable block by instance_id.

            Raises ValueError if instance_id belongs to a fixed anchor block.
            \"\"\"
            fixed_ids: dict[str, str] = st.session_state[_FIXED_IDS_KEY]
            if instance_id in fixed_ids.values():
                raise ValueError("Cannot remove fixed anchor blocks from the chain")
            blocks: list[dict[str, str]] = st.session_state[_STATE_KEY]
            st.session_state[_STATE_KEY] = [b for b in blocks if b["instance_id"] != instance_id]

        # ------------------------------------------------------------------
        def move_block(self, instance_id: str, direction: str = "up") -> None:
            \"\"\"Move a configurable block up or down within the configurable zone.

            Args:
                instance_id: The block to move.
                direction: 'up' moves earlier in the chain; 'down' moves later.

            Raises ValueError if instance_id belongs to a fixed anchor block.
            \"\"\"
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
            \"\"\"Returns the raw {block_type, instance_id} list for configurable blocks.\"\"\"
            return st.session_state.get(_STATE_KEY, [])

        # ------------------------------------------------------------------
        def is_fixed(self, instance_id: str) -> bool:
            \"\"\"Returns True if instance_id belongs to a fixed anchor block.\"\"\"
            fixed_ids: dict[str, str] = st.session_state.get(_FIXED_IDS_KEY, {})
            return instance_id in fixed_ids.values()

        # ------------------------------------------------------------------
        def get_fixed_instance_id(self, block_type: str) -> str | None:
            \"\"\"Returns the stable instance_id for a fixed anchor block type, or None.\"\"\"
            fixed_ids: dict[str, str] = st.session_state.get(_FIXED_IDS_KEY, {})
            return fixed_ids.get(block_type)
""")


def _write_if_missing(path: str, content: str) -> None:
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)


def _bootstrap_blocks() -> None:
    """Create blocks/ and chain/ directory trees with __init__.py stubs."""
    dirs = [
        os.path.join(_ROOT, "blocks"),
        os.path.join(_ROOT, "blocks", "impairments"),
        os.path.join(_ROOT, "blocks", "fixed"),
        os.path.join(_ROOT, "blocks", "pulse_shaping"),
        os.path.join(_ROOT, "chain"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        _write_if_missing(os.path.join(d, "__init__.py"), "")

    _write_if_missing(os.path.join(_ROOT, "blocks", "base.py"), _BASE_PY)
    _write_if_missing(os.path.join(_ROOT, "blocks", "registry.py"), _REGISTRY_PY)
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "impairments", "iq_gain_mismatch.py"),
        _IQ_GAIN_MISMATCH_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "impairments", "iq_phase_mismatch.py"),
        _IQ_PHASE_MISMATCH_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "impairments", "phase_noise_simple.py"),
        _PHASE_NOISE_SIMPLE_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "impairments", "pa_nonlinearity_simple.py"),
        _PA_NONLINEARITY_SIMPLE_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "fixed", "bit_source.py"),
        _BIT_SOURCE_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "fixed", "iq_modulator.py"),
        _IQ_MODULATOR_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "fixed", "channel_awgn.py"),
        _CHANNEL_AWGN_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "blocks", "fixed", "adc_quantizer.py"),
        _ADC_QUANTIZER_PY,
    )
    _write_if_missing(
        os.path.join(_ROOT, "chain", "manager.py"),
        _CHAIN_MANAGER_PY,
    )


_bootstrap_blocks()
