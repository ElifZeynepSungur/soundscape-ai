import numpy as np

from conftest import synth
from soundscape.audio.features import (
    FEATURE_DIM,
    N_MELS,
    extract_features,
    feature_names,
    log_mel_spectrogram,
)
from soundscape.config import SAMPLE_RATE


def test_feature_vector_has_fixed_size_and_is_finite():
    for seconds in (1.0, 3.0, 10.0):
        vec = extract_features(synth("noise", seconds), SAMPLE_RATE)
        assert vec.shape == (FEATURE_DIM,)
        assert np.all(np.isfinite(vec))


def test_feature_names_match_vector():
    names = feature_names()
    assert len(names) == FEATURE_DIM
    assert len(set(names)) == FEATURE_DIM


def test_features_are_deterministic():
    y = synth("noise")
    np.testing.assert_array_equal(extract_features(y, SAMPLE_RATE), extract_features(y, SAMPLE_RATE))


def test_features_differ_between_sounds():
    a = extract_features(synth("sine"), SAMPLE_RATE)
    b = extract_features(synth("noise"), SAMPLE_RATE)
    assert not np.allclose(a, b)


def test_log_mel_shape():
    S = log_mel_spectrogram(synth("sine"), SAMPLE_RATE)
    assert S.shape[0] == N_MELS
    assert S.max() <= 0.0  # dB relative to the maximum
