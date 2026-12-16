import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from conftest import synth
from soundscape.audio.features import FEATURE_DIM
from soundscape.config import CLASSES, SAMPLE_RATE
from soundscape.models.predict import (
    is_uncertain,
    load_model_bundle,
    model_info,
    predict,
    predict_signal,
    save_model_bundle,
)

CONTRACT_KEYS = {
    "label",
    "confidence",
    "probabilities",
    "uncertain",
    "unfamiliar",
    "distance_ratio",
    "is_demo",
    "n_clips",
    "clip_probabilities",
    "elapsed_seconds",
}


@pytest.fixture
def tiny_model(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, FEATURE_DIM))
    y = [CLASSES[i % len(CLASSES)] for i in range(50)]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
    return save_model_bundle(pipe, tmp_path / "model.joblib")


def _check_contract(result, classes):
    assert set(result) == CONTRACT_KEYS
    assert set(result["probabilities"]) == set(classes)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["label"] == max(result["probabilities"], key=result["probabilities"].get)
    assert result["confidence"] == result["probabilities"][result["label"]]


def test_demo_mode_without_model(tmp_path):
    result = predict_signal(synth("noise"), SAMPLE_RATE, model_path=tmp_path / "missing.joblib")
    assert result["is_demo"] is True
    _check_contract(result, CLASSES)


def test_demo_mode_is_repeatable(tmp_path):
    missing = tmp_path / "missing.joblib"
    a = predict_signal(synth("noise"), SAMPLE_RATE, model_path=missing)
    b = predict_signal(synth("noise"), SAMPLE_RATE, model_path=missing)
    assert a["probabilities"] == b["probabilities"]


def test_trained_model_is_used(tiny_model):
    result = predict_signal(synth("sine"), SAMPLE_RATE, model_path=tiny_model)
    assert result["is_demo"] is False
    _check_contract(result, CLASSES)


def test_predict_from_file_and_clip_count(make_wav, tiny_model):
    result = predict(make_wav(kind="noise", seconds=25), model_path=tiny_model)
    assert result["n_clips"] == 3
    assert len(result["clip_probabilities"]) == 3


def test_signal_at_other_rate_is_resampled(tiny_model):
    result = predict_signal(synth("sine", sr=44_100), 44_100, model_path=tiny_model)
    assert result["n_clips"] == 1


def test_feature_version_mismatch_is_refused(tiny_model):
    bundle = joblib.load(tiny_model)
    bundle["feature_version"] = "v0"
    joblib.dump(bundle, tiny_model)
    with pytest.raises(ValueError, match="yeniden eğitin"):
        load_model_bundle(tiny_model)


@pytest.mark.parametrize(
    ("probs", "expected"),
    [
        ({"a": 0.9, "b": 0.1}, False),
        ({"a": 0.45, "b": 0.05, "c": 0.5}, True),  # ilk iki skor birbirine çok yakın
        ({"a": 0.4, "b": 0.2, "c": 0.2, "d": 0.2}, True),  # en yüksek skor çok düşük
    ],
)
def test_is_uncertain(probs, expected):
    assert is_uncertain(probs) is expected


def test_model_info(tmp_path, tiny_model):
    assert model_info(tmp_path / "missing.joblib") == {
        "is_demo": True, "path": str(tmp_path / "missing.joblib"), "version": "demo"}
    save_model_bundle(joblib.load(tiny_model)["pipeline"], tmp_path / "named.joblib",
                      model_name="Lojistik regresyon", accuracy=0.9, params={"C": 1})
    info = model_info(tmp_path / "named.joblib")
    assert info["is_demo"] is False and info["classes"] == sorted(CLASSES)
    assert (info["model_name"], info["accuracy"]) == ("Lojistik regresyon", 0.9)
    assert "pipeline" not in info and "params" not in info  # yalnızca kısa, tek değerli ek bilgiler
