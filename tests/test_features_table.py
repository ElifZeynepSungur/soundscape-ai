import numpy as np
import pytest

from soundscape.audio.features import FEATURE_DIM
from soundscape.data.features_table import load_feature_table, save_feature_table


def test_round_trip(tmp_path):
    X = np.random.default_rng(0).standard_normal((4, FEATURE_DIM))
    path = save_feature_table(
        X, ["home"] * 4, ["a001", "a001", "b002", "b002"], [f"f{i}.wav" for i in range(4)],
        out_path=tmp_path / "features.npz",
    )
    table = load_feature_table(path)
    np.testing.assert_allclose(table["X"], X.astype(np.float32))
    assert list(table["groups"]) == ["a001", "a001", "b002", "b002"]
    assert len(table["feature_names"]) == FEATURE_DIM


def test_wrong_width_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_feature_table(np.zeros((2, 3)), ["a", "b"], ["g", "g"], ["p", "q"], tmp_path / "f.npz")
