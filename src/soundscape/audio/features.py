"""Özellik çıkarma (sorumlu: 1. kişi).

SÖZLEŞME: sesi modelin girdisine çeviren TEK fonksiyon ``extract_features``.
Hem eğitimde hem uygulamada bu kullanılır. Bu fonksiyon değişirse
``FEATURE_VERSION`` artırılmalı: eski sürümle eğitilmiş modeller o zaman
sessizce yanlış tahmin vermek yerine hiç yüklenmez.
"""

from __future__ import annotations

import librosa
import numpy as np

FEATURE_VERSION = "v1"
N_MFCC = 40
N_MELS = 128
N_CONTRAST_BANDS = 6  # spectral_contrast, bant sayısının bir fazlası kadar satır verir


def mfcc(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC) -> np.ndarray:
    """MFCC matrisi, boyutu (n_mfcc, çerçeve sayısı). Uygulamadaki MFCC grafiği de bunu kullanır."""
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)


def log_mel_spectrogram(y: np.ndarray, sr: int, n_mels: int = N_MELS) -> np.ndarray:
    """dB cinsinden log-Mel spektrogram, boyutu (n_mels, çerçeve sayısı). Grafikler ve CNN için."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max)


def _frame_feature_names() -> list[str]:
    names = [f"mfcc_{i}" for i in range(N_MFCC)]
    names += [f"mfcc_d1_{i}" for i in range(N_MFCC)]
    names += [f"mfcc_d2_{i}" for i in range(N_MFCC)]
    names += ["spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "zcr", "rms"]
    names += [f"spectral_contrast_{i}" for i in range(N_CONTRAST_BANDS + 1)]
    return names


def feature_names() -> list[str]:
    """``extract_features`` sonucundaki her değerin adı, aynı sırayla.

    Random Forest'ın hangi özelliğe ne kadar önem verdiğini göstermek için işe yarar.
    """
    frame_names = _frame_feature_names()
    return [f"{n}_mean" for n in frame_names] + [f"{n}_std" for n in frame_names]


FEATURE_DIM = len(feature_names())


def extract_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Bir pencere için sabit uzunlukta (``FEATURE_DIM``,) özellik vektörü.

    Her çerçevede ölçülen özellikler zaman boyunca ortalama ve standart
    sapmayla özetlenir; böylece her uzunluktaki pencere aynı boyutta vektör verir.
    """
    m = mfcc(y, sr)
    frames = np.vstack(
        [
            m,
            librosa.feature.delta(m),
            librosa.feature.delta(m, order=2),
            librosa.feature.spectral_centroid(y=y, sr=sr),
            librosa.feature.spectral_bandwidth(y=y, sr=sr),
            librosa.feature.spectral_rolloff(y=y, sr=sr),
            librosa.feature.zero_crossing_rate(y),
            librosa.feature.rms(y=y),
            librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=N_CONTRAST_BANDS),
        ]
    )
    vec = np.concatenate([frames.mean(axis=1), frames.std(axis=1)])
    return vec.astype(np.float32)
