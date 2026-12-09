import numpy as np
import pytest

from conftest import synth
from soundscape.audio.quality import quality_flags, signal_stats
from soundscape.config import SAMPLE_RATE


def codes(y):
    return {f["code"] for f in quality_flags(signal_stats(y, SAMPLE_RATE))}


def test_clean_sine_levels():
    stats = signal_stats(synth("sine"), SAMPLE_RATE)  # genlik 0,5
    assert stats["peak_dbfs"] == pytest.approx(-6.02, abs=0.05)
    assert stats["rms_dbfs"] == pytest.approx(-9.03, abs=0.05)
    assert stats["crest_factor_db"] == pytest.approx(3.01, abs=0.05)
    assert stats["clipping_ratio"] == 0
    assert stats["silence_ratio"] == 0
    assert codes(synth("sine")) == set()


def test_clipping_is_flagged():
    assert "clipping" in codes(np.clip(4 * synth("sine"), -1, 1))


def test_mostly_silent_is_flagged():
    y = np.concatenate([synth("sine", 1.0), np.zeros(2 * SAMPLE_RATE, dtype=np.float32)])
    assert signal_stats(y, SAMPLE_RATE)["silence_ratio"] == pytest.approx(2 / 3, abs=0.02)
    assert "mostly_silent" in codes(y)


def test_dc_offset_is_flagged():
    assert "dc_offset" in codes(0.1 * synth("sine") + 0.05)


def test_very_quiet_is_flagged():
    assert "very_quiet" in codes(0.001 * synth("noise"))  # yaklaşık -80 dBFS


def test_quiet_office_level_is_not_a_defect():
    y = 0.008 * synth("noise")  # yaklaşık -62 dBFS, ofis kayıtlarının ortanca seviyesi
    assert codes(y) == set()
