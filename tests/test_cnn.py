"""CNN deneyinin girdi ve ağ testleri. PyTorch kurulu değilse ağ testi atlanır."""

from __future__ import annotations

import numpy as np
import pytest

from soundscape.config import SAMPLE_RATE
from soundscape.models import cnn


def test_logmel_has_fixed_shape():
    y = (0.1 * np.random.default_rng(0).standard_normal(SAMPLE_RATE * 10)).astype(np.float32)
    S = cnn.logmel(y)
    assert S.shape == (cnn.N_MELS, cnn.FRAMES) and S.dtype == np.float32


def test_fix_length_cuts_and_pads():
    S = np.arange(12, dtype=np.float32).reshape(2, 6)
    assert cnn.fix_length(S, 4).shape == (2, 4)
    padded = cnn.fix_length(S, 8)
    assert padded.shape == (2, 8) and padded[0, -1] == S.min()


def test_model_gives_one_score_per_class():
    torch = pytest.importorskip("torch")
    model = cnn.build_model(5).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 1, cnn.N_MELS, cnn.FRAMES))
    assert tuple(out.shape) == (2, 5)
