import librosa
import numpy as np
import pytest

from conftest import synth
from soundscape.audio.spectral import (
    band_energy_ratios,
    dominant_frequencies,
    fft_spectrum,
    spectral_cutoff,
    stft,
    stft_spectrogram,
)
from soundscape.config import SAMPLE_RATE


def tone(hz: float, seconds: float = 3.0, sr: int = SAMPLE_RATE, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def brickwall_noise(cutoff_hz: float, sr: int = 44_100, seconds: float = 3.0) -> np.ndarray:
    """``cutoff_hz`` üstü tamamen kesilmiş beyaz gürültü; MP3'teki alçak geçiren filtre gibi."""
    noise = np.random.default_rng(1).standard_normal(int(seconds * sr))
    spectrum = np.fft.rfft(noise)
    spectrum[np.fft.rfftfreq(len(noise), 1 / sr) > cutoff_hz] = 0
    return (0.1 * np.fft.irfft(spectrum, n=len(noise))).astype(np.float32)


def test_manual_stft_matches_librosa():
    y = synth("noise", 1.0)
    ours = stft(y, n_fft=2048, hop_length=512)
    ref = librosa.stft(y, n_fft=2048, hop_length=512, center=False)
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=1e-3, atol=1e-3)


def test_fft_finds_tone_and_level():
    freqs, db = fft_spectrum(tone(1000, amp=0.5), SAMPLE_RATE)
    peak = np.argmax(db)
    assert freqs[peak] == pytest.approx(1000, abs=1)
    assert db[peak] == pytest.approx(-6.0, abs=0.5)  # genlik 0,5 = -6 dBFS


def test_stft_spectrogram_axes():
    freqs, times, S_db = stft_spectrogram(synth("noise", 2.0), SAMPLE_RATE)
    assert S_db.shape == (len(freqs), len(times))
    assert S_db.max() == pytest.approx(0.0)
    assert freqs[-1] == pytest.approx(SAMPLE_RATE / 2)
    assert np.all(np.diff(times) > 0)


def test_dominant_frequency_of_tone():
    y = tone(440) + 0.01 * synth("noise")
    peaks = dominant_frequencies(y, SAMPLE_RATE)
    assert peaks[0]["hz"] == pytest.approx(440, abs=11)


@pytest.mark.parametrize(("hz", "band"), [(100, "low_0_250"), (1000, "mid_250_2000"), (3000, "high_2000_6000")])
def test_band_energy_follows_tone(hz, band):
    ratios = band_energy_ratios(tone(hz), SAMPLE_RATE)
    assert sum(ratios.values()) == pytest.approx(1.0, abs=1e-3)
    assert ratios[band] > 0.9


def test_cutoff_detected_after_brickwall():
    assert spectral_cutoff(brickwall_noise(8000), 44_100) == pytest.approx(8000, abs=300)


def test_no_cutoff_for_full_band_noise():
    noise = 0.1 * np.random.default_rng(2).standard_normal(3 * 44_100)
    assert spectral_cutoff(noise, 44_100) is None


def test_low_tone_is_not_a_cutoff():
    assert spectral_cutoff(tone(440, sr=44_100), 44_100) is None
