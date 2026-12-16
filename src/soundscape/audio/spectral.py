"""FFT ve STFT analizi (sorumlu: 1. kişi).

- ``fft_spectrum``: bütün sinyal üzerinde tek bir FFT; genel frekans içeriği.
- ``stft``: kısa zamanlı Fourier dönüşümü. Yöntem görünsün diye NumPy ile
  adım adım yazıldı (pencereleme, sonra her çerçeveye FFT); librosa ile
  karşılaştırılarak test edildi.
- ``stft_spectrogram``: STFT genliği dB cinsinden, frekans ve zaman eksenleriyle.
- ``welch_psd``: ortalamalı güç spektrumu; gürültüde tek bir FFT'den daha kararlı.
- ``dominant_frequencies``: en güçlü spektral tepeler (uğultu, motor, kuş...).
- ``band_energy_ratios``: enerjinin yorumlanabilir frekans bantlarına dağılımı.
- ``spectral_cutoff``: yüksek frekanslarda keskin bir "uçurum". Kayıplı
  sıkıştırmanın (MP3/AAC) ya da düşük hızdan yükseltmenin tipik izidir.
  Adli bir ipucudur, kanıt değildir.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

N_FFT = 2048
HOP_LENGTH = 512
EPS = 1e-12

# Yorumlanabilir frekans bantları, Hz cinsinden (üst sınır None = Nyquist frekansı).
BANDS: dict[str, tuple[float, float | None]] = {
    "low_0_250": (0.0, 250.0),  # uğultu, trafik, havalandırma, tren
    "mid_250_2000": (250.0, 2000.0),  # konuşmanın temel frekansları, çoğu makine
    "high_2000_6000": (2000.0, 6000.0),  # konuşmanın netliği, kuşlar, adım sesleri
    "air_6000_plus": (6000.0, None),  # yapraklar, rüzgâr, cızırtı
}


def fft_spectrum(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Bütün sinyalin genlik spektrumu, dBFS cinsinden (Hann penceresiyle).

    Tam ölçekli bir sinüs kendi frekansında yaklaşık 0 dB okunacak şekilde ölçeklenir.
    """
    window = np.hanning(len(y))
    spectrum = np.fft.rfft(y * window)
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    amplitude = np.abs(spectrum) / (window.sum() / 2)
    return freqs, 20 * np.log10(np.maximum(amplitude, EPS))


def stft(y: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Karmaşık sayılı STFT, boyutu (1 + n_fft // 2, çerçeve sayısı).

    1. sinyal ``n_fft`` örneklik, birbiriyle örtüşen çerçevelere bölünür;
       her çerçeve bir öncekinden ``hop_length`` örnek sonra başlar;
    2. spektral sızıntıyı azaltmak için her çerçeve Hann penceresiyle çarpılır;
    3. her çerçevenin FFT'si alınır.

    ``librosa.stft(y, n_fft, hop_length, center=False)`` ile aynı sonucu verir.
    """
    y = np.asarray(y, dtype=np.float32)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    frames = sliding_window_view(y, n_fft)[::hop_length]  # görünüm: veri kopyalanmaz
    window = signal.get_window("hann", n_fft).astype(np.float32)  # periyodik Hann
    return np.fft.rfft(frames * window, axis=1).T


def stft_spectrogram(
    y: np.ndarray, sr: int, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(frekanslar_hz, zamanlar_sn, S_db)``: en büyük değere göre dB cinsinden STFT genliği."""
    magnitude = np.abs(stft(y, n_fft, hop_length))
    S_db = 20 * np.log10(np.maximum(magnitude, EPS) / max(magnitude.max(), EPS))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    times = (np.arange(magnitude.shape[1]) * hop_length + n_fft / 2) / sr  # çerçeve ortaları
    return freqs, times, S_db


def welch_psd(y: np.ndarray, sr: int, n_fft: int = N_FFT) -> tuple[np.ndarray, np.ndarray]:
    """``(frekanslar_hz, psd_db)``: Welch yöntemiyle güç spektral yoğunluğu, dB cinsinden."""
    freqs, psd = signal.welch(y, fs=sr, window="hann", nperseg=min(n_fft, len(y)))
    return freqs, 10 * np.log10(np.maximum(psd, EPS))


def dominant_frequencies(
    y: np.ndarray, sr: int, k: int = 5, min_prominence_db: float = 6.0
) -> list[dict[str, float]]:
    """En güçlü ``k`` spektral tepe, en güçlüden başlayarak: ``[{"hz", "db"}]``."""
    freqs, psd_db = welch_psd(y, sr)
    peaks, _ = signal.find_peaks(psd_db, prominence=min_prominence_db)
    top = peaks[np.argsort(psd_db[peaks])[::-1][:k]]
    return [{"hz": round(float(freqs[i]), 1), "db": round(float(psd_db[i]), 1)} for i in top]


def band_energy_ratios(y: np.ndarray, sr: int) -> dict[str, float]:
    """Toplam enerjinin ``BANDS`` içindeki her banda düşen payı (toplamı 1)."""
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
    """Yüksek frekanslardaki keskin uçurumun frekansı ya da ``None``.

    Doğal kayıtlarda yüksek frekanslar yavaş yavaş azalır. Kayıplı
    sıkıştırıcılar ve hız yükseltme ise belli bir frekansın üstündeki her şeyi
    siler: ortalama seviye ``window_hz`` genişliğinde ``drop_db`` ya da daha
    fazla düşer ve Nyquist frekansına kadar düşük kalır. Yalnızca Nyquist'in
    ``min_fraction`` katından yüksekteki uçurumlar dikkate alınır; böylece tek
    bir alçak ton içeren sessiz bir ortam yanlışlıkla işaretlenmez.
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
    rest = (csum[n] - csum[idx]) / (n - idx)  # buradan Nyquist'e kadar ortalama seviye
    drop = below - above
    ok = (drop >= drop_db) & (below - rest >= drop_db) & (freqs[idx] >= min_fraction * sr / 2)
    if not ok.any():
        return None
    best = idx[ok][np.argmax(drop[ok])]
    return round(float(freqs[best]), 1)
