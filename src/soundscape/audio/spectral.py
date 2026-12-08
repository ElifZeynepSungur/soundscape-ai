"""FFT and STFT analysis (owner: Person 1).

- ``fft_spectrum``: one FFT over the whole signal: overall frequency content.
- ``stft``: short-time Fourier transform written out with NumPy (window,
  then FFT per frame) so the method is visible; tested against librosa.
- ``stft_spectrogram``: STFT magnitude in dB with its frequency/time axes.
- ``welch_psd``: averaged power spectrum, steadier than one FFT for noise.
- ``dominant_frequencies``: strongest spectral peaks (hum, engines, birds...).
- ``band_energy_ratios``: share of energy in interpretable bands.
- ``spectral_cutoff``: a sharp "cliff" in the high frequencies, typical of
  lossy encoding (MP3/AAC) or upsampling. Forensic hint, not proof.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

N_FFT = 2048
HOP_LENGTH = 512
EPS = 1e-12

# Interpretable frequency bands in Hz (upper bound None = Nyquist).
BANDS: dict[str, tuple[float, float | None]] = {
    "low_0_250": (0.0, 250.0),  # rumble, traffic, ventilation, trains
    "mid_250_2000": (250.0, 2000.0),  # speech fundamentals, most machinery
    "high_2000_6000": (2000.0, 6000.0),  # speech clarity, birds, footsteps
    "air_6000_plus": (6000.0, None),  # leaves, wind, hiss
}


def fft_spectrum(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude spectrum of the whole signal in dBFS (Hann window).

    Normalised so a full-scale sine reads about 0 dB at its frequency.
    """
    window = np.hanning(len(y))
    spectrum = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    amplitude = np.abs(spectrum) / (window.sum() / 2)
    return freqs, 20 * np.log10(np.maximum(amplitude, EPS))


def stft(y: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Complex STFT, shape (1 + n_fft // 2, n_frames).

    1. cut the signal into overlapping frames of ``n_fft`` samples, every
       ``hop_length`` samples;
    2. multiply each frame by a Hann window to limit spectral leakage;
    3. take the FFT of each frame.

    Equivalent to ``librosa.stft(y, n_fft, hop_length, center=False)``.
    """
    y = np.asarray(y, dtype=np.float32)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    frames = sliding_window_view(y, n_fft)[::hop_length]  # view: no copy
    window = signal.get_window("hann", n_fft).astype(np.float32)  # periodic Hann
    return np.fft.rfft(frames * window, axis=1).T


def stft_spectrogram(
    y: np.ndarray, sr: int, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(freqs_hz, times_s, S_db)``: STFT magnitude in dB relative to its maximum."""
    magnitude = np.abs(stft(y, n_fft, hop_length))
    S_db = 20 * np.log10(np.maximum(magnitude, EPS) / max(magnitude.max(), EPS))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    times = (np.arange(magnitude.shape[1]) * hop_length + n_fft / 2) / sr  # frame centres
    return freqs, times, S_db


def welch_psd(y: np.ndarray, sr: int, n_fft: int = N_FFT) -> tuple[np.ndarray, np.ndarray]:
    """``(freqs_hz, psd_db)``: Welch power spectral density in dB."""
    freqs, psd = signal.welch(y, fs=sr, window="hann", nperseg=min(n_fft, len(y)))
    return freqs, 10 * np.log10(np.maximum(psd, EPS))


def dominant_frequencies(
    y: np.ndarray, sr: int, k: int = 5, min_prominence_db: float = 6.0
) -> list[dict[str, float]]:
    """The ``k`` strongest spectral peaks, strongest first: ``[{"hz", "db"}]``."""
    freqs, psd_db = welch_psd(y, sr)
    peaks, _ = signal.find_peaks(psd_db, prominence=min_prominence_db)
    top = peaks[np.argsort(psd_db[peaks])[::-1][:k]]
    return [{"hz": round(float(freqs[i]), 1), "db": round(float(psd_db[i]), 1)} for i in top]


def band_energy_ratios(y: np.ndarray, sr: int) -> dict[str, float]:
    """Share of total energy in each of ``BANDS`` (sums to 1)."""
    freqs, psd = signal.welch(y, fs=sr, window="hann", nperseg=min(N_FFT, len(y)))
    total = max(float(psd.sum()), EPS)
    ratios = {}
    for name, (lo, hi) in BANDS.items():
        upper = freqs <= hi if hi is not None else np.ones_like(freqs, dtype=bool)
        lower = freqs >= lo if lo == 0 else freqs > lo
        ratios[name] = round(float(psd[lower & upper].sum()) / total, 4)
    return ratios


def spectral_cutoff(
    y: np.ndarray,
    sr: int,
    drop_db: float = 30.0,
    window_hz: float = 500.0,
    min_fraction: float = 0.25,
) -> float | None:
    """Frequency of a sharp high-frequency cliff, or ``None``.

    Natural recordings lose high frequencies gradually. Lossy encoders and
    upsampling remove everything above a fixed frequency, so the mean level
    falls by ``drop_db`` or more across ``window_hz`` and stays down up to
    the Nyquist frequency. Only cliffs above ``min_fraction`` of Nyquist are
    considered, so a quiet scene with one low tone is not flagged.
    """
    freqs, psd_db = welch_psd(y, sr, n_fft=4096)
    w = max(1, int(round(window_hz / (freqs[1] - freqs[0]))))
    if len(freqs) < 2 * w + 1:
        return None
    csum = np.concatenate([[0.0], np.cumsum(psd_db)])
    n = len(freqs)
    idx = np.arange(w, n - w)
    below = (csum[idx] - csum[idx - w]) / w
    above = (csum[idx + w] - csum[idx]) / w
    rest = (csum[n] - csum[idx]) / (n - idx)  # mean level from here to Nyquist
    drop = below - above
    ok = (drop >= drop_db) & (below - rest >= drop_db) & (freqs[idx] >= min_fraction * sr / 2)
    if not ok.any():
        return None
    best = idx[ok][np.argmax(drop[ok])]
    return round(float(freqs[best]), 1)
