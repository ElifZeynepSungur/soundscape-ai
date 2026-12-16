"""Sesi yükleme ve standart hâle getirme (sorumlu: 1. kişi).

SÖZLEŞME: diğer bütün modüller sese yalnızca ``load_audio`` üzerinden ulaşır;
böylece her ses tek kanallı (mono), float32 ve ``SAMPLE_RATE`` Hz olur.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from soundscape.config import CLIP_SECONDS, MIN_SECONDS, SAMPLE_RATE, SILENCE_PEAK


class AudioError(ValueError):
    """Dosya analiz edilemiyor (okunamıyor, çok kısa, sessiz...).

    Mesaj kullanıcıya olduğu gibi gösterildiği için Türkçe yazılır.
    """


def check_audio(y: np.ndarray, sr: int) -> None:
    """Sinyal analize uygun değilse ``AudioError`` fırlatır."""
    if y.size == 0:
        raise AudioError("Ses dosyası boş.")
    if not np.all(np.isfinite(y)):
        raise AudioError("Ses verisi geçersiz değerler (NaN/Inf) içeriyor.")
    if y.size < MIN_SECONDS * sr:
        raise AudioError(f"Kayıt çok kısa: en az {MIN_SECONDS:g} saniye olmalı.")
    if np.max(np.abs(y)) < SILENCE_PEAK:
        raise AudioError("Kayıt tamamen sessiz görünüyor.")


def load_audio(path: str | Path, sr: int | None = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Dosyayı tek kanallı float32 olarak yükler ve ``sr`` Hz'e çevirir.

    ``sr=None`` dosyanın kendi örnekleme hızını korur. Adli ve kalite
    kontrolleri bunu kullanır, çünkü hız dönüştürme bu ölçümleri bozar.

    Hatalar:
        AudioError: dosya okunamıyor, çok kısa ya da sessiz.
    """
    try:
        y, sr_out = librosa.load(path, sr=sr, mono=True)
    except Exception as exc:  # soundfile / audioread çok farklı hata türleri fırlatabiliyor
        raise AudioError(f"Ses dosyası okunamadı ({type(exc).__name__}).") from exc
    y = y.astype(np.float32, copy=False)
    check_audio(y, sr_out)
    return y, sr_out


def split_into_clips(
    y: np.ndarray, sr: int = SAMPLE_RATE, clip_seconds: float = CLIP_SECONDS
) -> list[np.ndarray]:
    """Sinyali art arda ``clip_seconds`` saniyelik pencerelere böler.

    Bir pencereden kısa sinyal olduğu gibi döndürülür. Sondaki artık parça,
    en az yarım pencere uzunluğundaysa (doldurulmadan) korunur, değilse atılır.
    """
    clip_len = int(round(clip_seconds * sr))
    if len(y) <= clip_len:
        return [y]
    n_full = len(y) // clip_len
    clips = [y[i * clip_len : (i + 1) * clip_len] for i in range(n_full)]
    rest = y[n_full * clip_len :]
    if len(rest) >= clip_len // 2:
        clips.append(rest)
    return clips
