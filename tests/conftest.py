"""Ortak test hazırlıkları (fixture). Testler gerçek veri setine ihtiyaç duymaz: sesler yapay olarak üretilir."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from soundscape.config import SAMPLE_RATE


def synth(kind: str = "sine", seconds: float = 3.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    if kind == "sine":
        return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    if kind == "noise":
        return (0.1 * np.random.default_rng(0).standard_normal(t.size)).astype(np.float32)
    if kind == "silence":
        return np.zeros(t.size, dtype=np.float32)
    raise ValueError(kind)


@pytest.fixture
def make_wav(tmp_path):
    """Üretici: yapay bir WAV dosyası yazar ve yolunu döndürür."""

    def _make(
        name: str = "tone.wav",
        kind: str = "sine",
        seconds: float = 3.0,
        sr: int = 44_100,
        channels: int = 2,
    ):
        mono = synth(kind, seconds, sr)
        data = np.column_stack([mono] * channels) if channels > 1 else mono
        path = tmp_path / name
        sf.write(path, data, sr, subtype="PCM_16")
        return path

    return _make
