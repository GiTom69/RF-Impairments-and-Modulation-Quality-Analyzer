import numpy as np

def compute_fft(signal: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the FFT of a signal and return the frequency bins and their corresponding magnitudes.

    Parameters:
    signal (np.ndarray): The input signal to analyze.
    sampling_rate (float): The sampling rate of the signal in Hz.

    Returns:
    freqs (np.ndarray): The frequency bins corresponding to the FFT output.
    magnitudes (np.ndarray): The magnitudes of the FFT output.
    """
    n = len(signal)
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    fft_result = np.fft.fft(signal)
    
    # Get the frequency bins
    freqs = np.fft.fftfreq(n, d=1/sampling_rate)
    
    # Get the magnitudes of the FFT
    magnitudes = np.abs(fft_result) / n  # Normalize by the number of samples
    
    return freqs, magnitudes

def compute_power_spectrum(
    signal: np.ndarray,
    sampling_rate: float,
    nperseg: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed Welch Power Spectral Density (W/Hz) in pure NumPy.

    Returns (freqs_hz, psd_w_per_hz) sorted from -fs/2 to +fs/2.
    """
    sig = np.asarray(signal, dtype=np.complex128)
    n = len(sig)
    if n == 0 or sampling_rate <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    seg_len = min(n, max(int(nperseg), 16))
    hop = max(seg_len // 2, 1)
    window = np.hanning(seg_len)
    win_energy = float(np.sum(window ** 2))
    if win_energy <= 0.0:
        win_energy = float(seg_len)

    num_segments = max((n - seg_len) // hop + 1, 1)
    psd_acc = np.zeros(seg_len, dtype=np.float64)
    for i in range(num_segments):
        start = i * hop
        segment = sig[start : start + seg_len]
        if len(segment) < seg_len:
            segment = np.pad(segment, (0, seg_len - len(segment)))
        spectrum = np.fft.fft(segment * window)
        psd_acc += (np.abs(spectrum) ** 2) / (win_energy * float(sampling_rate))

    psd = np.fft.fftshift(psd_acc / float(num_segments))
    freqs = np.fft.fftshift(np.fft.fftfreq(seg_len, d=1.0 / float(sampling_rate)))
    return freqs, psd

def compute_spectrogram(signal: np.ndarray, sampling_rate: float, window_size: int, hop_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the spectrogram of a signal.

    Parameters:
    signal (np.ndarray): The input signal to analyze.
    sampling_rate (float): The sampling rate of the signal in Hz.
    window_size (int): The size of the window for FFT in samples.
    hop_size (int): The hop size between windows in samples.

    Returns:
    freqs (np.ndarray): The frequency bins corresponding to the spectrogram.
    times (np.ndarray): The time bins corresponding to the spectrogram.
    spectrogram (np.ndarray): The spectrogram of the signal.
    """
    n = len(signal)
    if n < window_size or window_size <= 0 or hop_size <= 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
        )
    num_windows = (n - window_size) // hop_size + 1
    window = np.hanning(window_size)
    window_power = float(np.mean(window ** 2)) or 1.0

    spectrogram = []
    freqs = np.fft.fftfreq(window_size, d=1 / sampling_rate)

    for i in range(num_windows):
        start = i * hop_size
        end = start + window_size
        windowed_signal = signal[start:end] * window
        _, magnitudes = compute_fft(windowed_signal, sampling_rate)
        spectrogram.append((magnitudes ** 2) / window_power)

    spectrogram = np.array(spectrogram).T  # Transpose to get frequencies as rows and time as columns
    times = np.arange(num_windows) * (hop_size / sampling_rate)

    return freqs, times, spectrogram

def compute_phase_spectrum(signal: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the phase spectrum of a signal.

    Parameters:
    signal (np.ndarray): The input signal to analyze.
    sampling_rate (float): The sampling rate of the signal in Hz.

    Returns:
    freqs (np.ndarray): The frequency bins corresponding to the phase spectrum.
    phase_spectrum (np.ndarray): The phase spectrum of the signal in radians.
    """
    n = len(signal)
    fft_result = np.fft.fft(signal)
    
    # Get the frequency bins
    freqs = np.fft.fftfreq(n, d=1/sampling_rate)
    
    # Get the phase spectrum
    phase_spectrum = np.angle(fft_result)
    
    return freqs, phase_spectrum

def compute_obw_bounds(
    freqs: np.ndarray,
    power_spectrum: np.ndarray,
    power_threshold: float = 0.99,
) -> tuple[float, float, float]:
    """Return (obw_hz, f_lower_hz, f_upper_hz) enclosing `power_threshold` of total power."""
    if len(freqs) == 0 or len(power_spectrum) == 0:
        return 0.0, 0.0, 0.0

    order = np.argsort(freqs)
    f_sorted = np.asarray(freqs, dtype=np.float64)[order]
    p_sorted = np.asarray(power_spectrum, dtype=np.float64)[order]
    total_power = float(np.sum(p_sorted))
    if total_power <= 0.0:
        return 0.0, 0.0, 0.0

    cumulative_power = np.cumsum(p_sorted)
    half_tail = (1.0 - power_threshold) / 2.0
    lower_idx = int(np.searchsorted(cumulative_power, half_tail * total_power))
    upper_idx = int(np.searchsorted(cumulative_power, (1.0 - half_tail) * total_power))
    lower_idx = min(max(lower_idx, 0), len(f_sorted) - 1)
    upper_idx = min(max(upper_idx, lower_idx), len(f_sorted) - 1)

    f_lower = float(f_sorted[lower_idx])
    f_upper = float(f_sorted[upper_idx])
    return float(abs(f_upper - f_lower)), f_lower, f_upper


def compute_OBW(signal: np.ndarray, sampling_rate: float, power_threshold: float = 0.99) -> float:
    """Compute the Occupied Bandwidth (OBW) of a signal in Hz."""
    freqs, power_spectrum = compute_power_spectrum(signal, sampling_rate)
    obw, _, _ = compute_obw_bounds(freqs, power_spectrum, power_threshold=power_threshold)
    return obw


def compute_SNR(signal: np.ndarray, reference: np.ndarray | None = None) -> float:
    """Compute SNR in dB against `reference` (or return 0.0 if reference is omitted)."""
    if reference is None:
        return 0.0
    n = min(len(signal), len(reference))
    if n == 0:
        return 0.0
    sig_power = float(np.mean(np.abs(reference[:n]) ** 2))
    noise_power = float(np.mean(np.abs(signal[:n] - reference[:n]) ** 2))
    if sig_power <= 0.0:
        return 0.0
    if noise_power <= 1e-30:
        return float(np.inf)
    return float(10.0 * np.log10(sig_power / noise_power))