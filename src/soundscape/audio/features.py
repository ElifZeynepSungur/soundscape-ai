"""Feature extraction (owner: Person 1).

CONTRACT: ``extract_features`` is the ONLY function that turns audio into a
model input, used both in training and in the app. If you change it, bump
``FEATURE_VERSION``: models trained on the old version will then refuse to
load instead of silently giving wrong predictions.
"""

from __future__ import annotations

import librosa
import numpy as np

FEATURE_VERSION = "v1"
N_MFCC = 40
N_MELS = 128
N_CONTRAST_BANDS = 6  # spectral_contrast returns n_bands + 1 rows


def mfcc(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC) -> np.ndarray:
    """MFCC matrix, shape (n_mfcc, frames). Also used for the app's MFCC plot."""
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)


def log_mel_spectrogram(y: np.ndarray, sr: int, n_mels: int = N_MELS) -> np.ndarray:
    """Log-Mel spectrogram in dB, shape (n_mels, frames). For plots and the CNN."""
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
    """Names of the vector returned by ``extract_features``, in order.

    Useful for Random Forest feature importances.
    """
    frame_names = _frame_feature_names()
    return [f"{n}_mean" for n in frame_names] + [f"{n}_std" for n in frame_names]


FEATURE_DIM = len(feature_names())


def extract_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Fixed-size feature vector (``FEATURE_DIM``,) for one clip.

    Frame-level features are summarised by their mean and standard deviation
    over time, so clips of any length give vectors of the same size.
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
