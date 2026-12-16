"""Tanınmayan ses kontrolü: sınırın hesaplanması, tahmin, ekran ve PDF."""

import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from conftest import synth
from soundscape.audio.features import FEATURE_DIM, extract_features
from soundscape.config import CLASSES, DEFAULT_MODEL_PATH, SAMPLE_RATE
from soundscape.engine import analyze_file
from soundscape.models.familiarity import distances, fit_familiarity
from soundscape.models.predict import predict_signal, save_model_bundle
from soundscape.report.pdf_report import build_pdf_report
from soundscape.report.presentation import UNCERTAIN_NOTICE, UNFAMILIAR_NOTICE, prediction_notice
from soundscape.ui import components as ui


@pytest.fixture(scope="module")
def noise_model(tmp_path_factory):
    """Yalnızca gürültü kayıtları görmüş bir model: gürültüyü tanır, düdüğü tanımaz."""
    rng = np.random.default_rng(0)
    base = extract_features(synth("noise"), SAMPLE_RATE)
    X = base + rng.standard_normal((60, FEATURE_DIM)) * (np.abs(base) * 0.05 + 1e-3)
    y = [CLASSES[i % len(CLASSES)] for i in range(60)]
    pipe = make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)).fit(X, y)
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    return save_model_bundle(pipe, path, familiarity=fit_familiarity(X, np.repeat(np.arange(20), 3)))


def test_limit_keeps_requested_share():
    X = np.random.default_rng(1).standard_normal((200, 8))
    groups = np.repeat(np.arange(50), 4)
    strict, loose = (fit_familiarity(X, groups, coverage=c)["limit"] for c in (0.5, 0.95))
    assert 0 < strict < loose
    fam = fit_familiarity(X, groups)
    assert distances(fam, X) == pytest.approx(0, abs=1e-3)  # eğitim kayıtlarının kendisi
    assert distances(fam, X[:1] + 100)[0] > fam["limit"]


def test_unfamiliar_sound_is_never_certain(noise_model):
    known = predict_signal(synth("noise"), SAMPLE_RATE, model_path=noise_model)
    assert known["unfamiliar"] is False and known["distance_ratio"] < 1
    strange = predict_signal(synth("sine"), SAMPLE_RATE, model_path=noise_model)
    assert strange["unfamiliar"] is True and strange["distance_ratio"] > 1
    assert strange["uncertain"] is True


def test_model_without_the_check_still_works(tmp_path, noise_model):
    import joblib

    old = save_model_bundle(joblib.load(noise_model)["pipeline"], tmp_path / "eski.joblib")
    result = predict_signal(synth("sine"), SAMPLE_RATE, model_path=old)
    assert result["unfamiliar"] is False and result["distance_ratio"] is None


def test_screen_hides_scene_and_percent():
    pred = {"label": "home", "confidence": 0.95, "uncertain": True, "unfamiliar": True, "is_demo": False,
            "probabilities": {"home": 0.95, "forest_path": 0.05}}
    card = ui.result_hero(pred, 0)
    assert "Tanınmayan ses" in card and "Tahmin güvenilir değil" in card
    assert "%95" not in card and "Ev" not in card and "Net tahmin" not in card and "ss-ring" not in card
    assert prediction_notice(pred) == UNFAMILIAR_NOTICE
    assert prediction_notice({**pred, "unfamiliar": False}) == UNCERTAIN_NOTICE
    assert prediction_notice({**pred, "unfamiliar": False, "uncertain": False}) is None


def test_pdf_for_unfamiliar_sound(make_wav, noise_model):
    result = analyze_file(make_wav(kind="sine"), model_path=noise_model)
    assert result.prediction["unfamiliar"]
    assert bytes(build_pdf_report(result)[:4]) == b"%PDF"


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="eğitilmiş model yok")
def test_shipped_model_rejects_a_whistle():
    t = np.arange(SAMPLE_RATE * 10) / SAMPLE_RATE
    whistle = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert predict_signal(whistle, SAMPLE_RATE)["unfamiliar"]
