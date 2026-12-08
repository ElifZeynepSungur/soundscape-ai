import numpy as np
import pytest

from soundscape.audio.preprocess import AudioError, load_audio, split_into_clips
from soundscape.config import SAMPLE_RATE


def test_load_audio_is_mono_float32_at_target_rate(make_wav):
    y, sr = load_audio(make_wav(seconds=3.0, sr=44_100, channels=2))
    assert sr == SAMPLE_RATE
    assert y.ndim == 1
    assert y.dtype == np.float32
    assert abs(len(y) - 3 * SAMPLE_RATE) < SAMPLE_RATE * 0.01


def test_corrupt_file_raises(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not audio")
    with pytest.raises(AudioError):
        load_audio(bad)


def test_too_short_file_raises(make_wav):
    with pytest.raises(AudioError, match="kısa"):
        load_audio(make_wav(seconds=0.5))


def test_silent_file_raises(make_wav):
    with pytest.raises(AudioError, match="sessiz"):
        load_audio(make_wav(kind="silence"))


def test_split_keeps_long_remainder():
    clips = split_into_clips(np.zeros(25 * SAMPLE_RATE), SAMPLE_RATE, clip_seconds=10)
    assert [len(c) / SAMPLE_RATE for c in clips] == [10, 10, 5]


def test_split_drops_short_remainder():
    clips = split_into_clips(np.zeros(23 * SAMPLE_RATE), SAMPLE_RATE, clip_seconds=10)
    assert [len(c) / SAMPLE_RATE for c in clips] == [10, 10]


def test_split_short_signal_is_one_clip():
    y = np.zeros(3 * SAMPLE_RATE)
    clips = split_into_clips(y, SAMPLE_RATE, clip_seconds=10)
    assert len(clips) == 1 and len(clips[0]) == len(y)
