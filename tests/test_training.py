"""Eğitim, değerlendirme ve sonuç özeti testleri. Veri yapay olarak üretilir."""

from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pytest

from soundscape.config import CLASSES
from soundscape.models import evaluate as ev
from soundscape.models import summary, train


def fake_table(n_groups_per_class: int = 30, per_group: int = 2, seed: int = 0) -> dict:
    """Her sınıfın ortalaması farklı, yapay bir özellik tablosu."""
    rng = np.random.default_rng(seed)
    X, y, groups, paths = [], [], [], []
    for ci, label in enumerate(CLASSES):
        for g in range(n_groups_per_class):
            for k in range(per_group):
                row = rng.standard_normal(264)
                row[ci * 5:(ci + 1) * 5] += 3.0
                X.append(row)
                y.append(label)
                groups.append(f"{label}_{g}")
                paths.append(f"data/processed/{label}/{label}_{g}_{k}.wav")
    return {"X": np.array(X), "y": np.array(y), "groups": np.array(groups), "paths": np.array(paths)}


def test_group_split_keeps_groups_apart():
    groups = np.repeat(np.arange(40), 5)
    tr, va, te = train.group_split(groups)
    assert sorted(np.concatenate([tr, va, te]).tolist()) == list(range(len(groups)))
    sets = [set(groups[i]) for i in (tr, va, te)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert 0.6 < len(tr) / len(groups) < 0.8


def test_check_split_stops_on_missing_class():
    y = np.array(["home"] * 6 + ["office"] * 2)
    groups = np.arange(8)
    with pytest.raises(SystemExit, match="eksik sınıflar"):
        train.check_split(y, groups, np.arange(6), np.array([6]), np.array([7]))


def test_candidate_grids_match_pipelines():
    for pipeline, grid in train.make_candidates().values():
        pipeline.set_params(**{k: v[0] for k, v in grid.items()})


def test_confusion_rows_sum_to_one():
    m = ev.confusion(["home", "home", "office"], ["home", "office", "office"], ["home", "office"])
    assert np.allclose(m.sum(axis=1), 1)
    assert m[0, 0] == pytest.approx(0.5)


def test_plot_confusion_matrix_draws():
    fig = ev.plot_confusion_matrix(["home", "office"], ["home", "home"], ["home", "office"], "Deneme")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue()[:4] == b"\x89PNG"


def test_misclassified_most_confident_first():
    rows = ev.misclassified(["a", "b", "c"], ["a", "x", "y"], ["1.wav", "2.wav", "3.wav"], [0.9, 0.6, 0.8])
    assert [r["path"] for r in rows] == ["3.wav", "2.wav"]
    assert rows[0] == {"path": "3.wav", "true": "c", "predicted": "y", "confidence": 0.8}


def test_suggest_thresholds_flags_unsure_mistakes():
    classes = ["a", "b"]
    sure_right = [[0.95, 0.05]] * 18
    unsure_wrong = [[0.55, 0.45]] * 2
    proba = np.array(sure_right + unsure_wrong)
    y = ["a"] * 18 + ["b"] * 2
    th = ev.suggest_thresholds(proba, y, classes)
    assert th["accuracy_sure"] == 1.0 and th["coverage"] == pytest.approx(0.9)
    assert th["errors_flagged"] == 1.0


def test_time_inference_measures_each_file(make_wav, tmp_path):
    seconds = ev.time_inference([make_wav(seconds=2.0)], model_path=tmp_path / "yok.joblib")
    assert seconds > 0
    with pytest.raises(ValueError):
        ev.time_inference([])


def test_training_end_to_end(tmp_path, monkeypatch):
    table = fake_table()
    model_path = tmp_path / "model.joblib"
    results = tmp_path / "sonuclar"

    real_candidates = train.make_candidates

    def small_candidates():
        candidates = real_candidates()
        return {
            "svm": (candidates["svm"][0], {"clf__C": [1]}),
            "random_forest": (candidates["random_forest"][0], {"clf__n_estimators": [20]}),
        }

    real_save = train.save_model_bundle
    monkeypatch.setattr(train, "load_feature_table", lambda: table)
    monkeypatch.setattr(train, "make_candidates", small_candidates)
    monkeypatch.setattr(train, "save_model_bundle", lambda pipe, **kw: real_save(pipe, model_path, **kw))
    monkeypatch.setattr(train, "RESULTS_DIR", results)
    train.main()

    bundle = joblib.load(model_path)
    assert bundle["model_name"] in {"SVM", "Random Forest"}
    assert 0.9 <= bundle["accuracy"] <= 1.0
    assert set(bundle["metrics"]["candidates"]) == {"svm", "random_forest"}
    assert bundle["familiarity"]["limit"] > 0
    for name in ("karisiklik_matrisi.png", "yanlis_tahminler.csv", "sonuclar.json", "ozet.md"):
        assert (results / name).exists(), name
    saved = json.loads((results / "sonuclar.json").read_text(encoding="utf-8"))
    assert saved["model_name"] == bundle["model_name"]
    assert "Model sonuçları" in (results / "ozet.md").read_text(encoding="utf-8")

    # CNN deneyinin sonucu varsa özete eklenir.
    summary.save_json(results / "cnn.json", {
        "val_macro_f1": 0.8, "val_accuracy": 0.85, "test_accuracy": 0.9, "test_macro_f1": 0.88,
        "test_f1": {c: 0.9 for c in CLASSES}, "epochs_run": 10, "best_epoch": 7, "note": "Deneme notu.",
    })
    text = summary.write_summary(results).read_text(encoding="utf-8")
    assert "CNN deneyi" in text and "Deneme notu." in text
