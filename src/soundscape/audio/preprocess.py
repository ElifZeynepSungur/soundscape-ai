"""Loading and standardising audio (owner: Person 1).

CONTRACT: every other module gets audio only through ``load_audio``, so all
audio is mono float32 at ``SAMPLE_RATE`` Hz.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from soundscape.config import CLIP_SECONDS, MIN_SECONDS, SAMPLE_RATE, SILENCE_PEAK


class AudioError(ValueError):
    """The file cannot be analysed (unreadable, too short, silent...).

    The message is shown to the user as is, so it is written in Turkish.
    """


def check_audio(y: np.ndarray, sr: int) -> None:
    """Raise ``AudioError`` if the signal is unusable for analysis."""
    if y.size == 0:
        raise AudioError("Ses dosyası boş.")
    if not np.all(np.isfinite(y)):
        raise AudioError("Ses verisi geçersiz değerler (NaN/Inf) içeriyor.")
    if y.size < MIN_SECONDS * sr:
        raise AudioError(f"Kayıt çok kısa: en az {MIN_SECONDS:g} saniye olmalı.")
    if np.max(np.abs(y)) < SILENCE_PEAK:
        raise AudioError("Kayıt tamamen sessiz görünüyor.")


def load_audio(path: str | Path, sr: int | None = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load a file as mono float32 resampled to ``sr`` Hz.

    ``sr=None`` keeps the native rate (needed for forensic and quality
    checks, which resampling would distort).

    Raises:
        AudioError: the file is unreadable, too short or silent.
    """
    try:
        y, sr_out = librosa.load(path, sr=sr, mono=True)
    except Exception as exc:  # soundfile / audioread raise many different types
        raise AudioError(f"Ses dosyası okunamadı ({type(exc).__name__}).") from exc
    y = y.astype(np.float32, copy=False)
    check_audio(y, sr_out)
    return y, sr_out


def split_into_clips(
    y: np.ndarray, sr: int = SAMPLE_RATE, clip_seconds: float = CLIP_SECONDS
) -> list[np.ndarray]:
    """Cut a signal into consecutive ``clip_seconds`` windows.

    A signal shorter than one window is returned whole. A trailing remainder
    is kept (unpadded) only if it is at least half a window long.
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
