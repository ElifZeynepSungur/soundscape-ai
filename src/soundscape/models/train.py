"""Model eğitimi ve modellerin karşılaştırılması (sorumlu: 2. kişi).

Çalıştırma:  python -m soundscape.models.train

Adımlar:
1. ``data = load_feature_table()`` X, y ve groups değerlerini verir.
2. Veri eğitim / doğrulama / test olarak GRUBA GÖRE (kayıt yerine göre)
   bölünür, asla rastgele bölünmez: rastgele bölmede aynı kaydın parçaları
   iki tarafa da düşer ve doğruluk yanıltıcı biçimde yüksek çıkar.
3. ``make_candidates()`` içindeki her aday
   ``GridSearchCV(cv=GroupKFold(5), scoring="f1_macro")`` ile ayarlanır;
   ``fit`` çağrısına ``groups=`` verilir.
4. Adaylar doğrulama verisinde karşılaştırılır: makro F1, doğruluk, tahmin
   süresi. Düşük güven eşikleri, kazananın eğitim + doğrulama verisindeki
   çapraz doğrulama tahminlerinden önerilir (``suggest_thresholds``).
   Aynı veriden tanınmayan ses sınırı da hesaplanır (``familiarity.py``).
5. Kazanan model eğitim + doğrulama verisiyle yeniden eğitilir, test
   verisinde YALNIZCA BİR KEZ değerlendirilir ve ``models/best_model.joblib``
   olarak kaydedilir.
6. Karşılaştırma tablosu, karışıklık matrisi ve yanlış tahmin edilen dosyalar
   ``docs/sonuclar/`` klasörüne yazılır (bkz. ``summary.py``).
"""

from __future__ import annotations

import csv
import math
import time
import warnings

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from soundscape.config import CLASSES, CLASS_NAMES_TR, PROJECT_ROOT, RESULTS_DIR
from soundscape.data.features_table import load_feature_table
from soundscape.models.evaluate import (
    confusion,
    evaluate,
    misclassified,
    plot_confusion_matrix,
    suggest_thresholds,
    time_inference,
)
from soundscape.models.familiarity import distances, fit_familiarity
from soundscape.models.predict import save_model_bundle
from soundscape.models.summary import save_json, write_summary

RANDOM_STATE = 42
MODEL_NAMES = {"svm": "SVM", "random_forest": "Random Forest"}
TIMING_FILES = 30  # süre ölçümünde kullanılan test dosyası sayısı


def make_candidates() -> dict[str, tuple[Pipeline, dict]]:
    """Başlangıç için model hatları (pipeline) ve arama ızgaraları; istediğiniz gibi değiştirin.

    Ölçekleyiciyi (scaler) her zaman pipeline'ın İÇİNDE tutun: böylece
    kaydedilen model uygulamada da tam olarak aynı ölçeklemeyi uygular.

    SVM'de ``probability=True`` bilerek kullanılıyor: scikit-learn 1.9 bunun
    yerine ``CalibratedClassifierCV`` öneriyor, ama denendiğinde o yöntem
    neredeyse her tahmine %80 civarında güven verdi ve güven, doğru ile yanlışı
    ayırt etmez oldu. Seçenek 1.11'de kalkacağı için ``requirements.txt``
    scikit-learn sürümünü sabitler; uyarı ``main`` içinde susturulur.
    """
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced",
                        random_state=RANDOM_STATE)),
        ]
    )
    svm_grid = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]}

    rf = Pipeline(
        [
            ("clf", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                           random_state=RANDOM_STATE)),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [None, 20],
        "clf__min_samples_leaf": [1, 2],
    }
    return {"svm": (svm, svm_grid), "random_forest": (rf, rf_grid)}


def group_split(
    groups: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(eğitim, doğrulama, test)`` indisleri; hiçbir grup birden fazla kümede yer almaz.

    İki kez ``GroupShuffleSplit`` uygulanır: önce test ayrılır, sonra kalan
    veriden doğrulama. Her sınıfın her kümede bulunduğu ``check_split`` ile
    kontrol edilir.
    """
    indices = np.arange(len(groups))

    test_split = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    remaining, test = next(test_split.split(indices, groups=groups))

    # Doğrulama oranı, test ayrıldıktan sonra kalan veriye göre hesaplanır.
    val_split = GroupShuffleSplit(
        n_splits=1, test_size=val_size / (1 - test_size), random_state=seed
    )
    train_local, val_local = next(
        val_split.split(remaining, groups=groups[remaining])
    )

    return remaining[train_local], remaining[val_local], test


def check_split(y: np.ndarray, groups: np.ndarray, train, val, test) -> None:
    """Bölme hatalıysa açıklayıcı bir mesajla durur."""
    classes = set(y)
    for split_name, indices in (("eğitim", train), ("doğrulama", val), ("test", test)):
        missing = classes - set(y[indices])
        if missing:
            raise SystemExit(f"{split_name} bölümünde eksik sınıflar: {', '.join(sorted(missing))}")
    sets = [set(groups[i]) for i in (train, val, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise SystemExit("Aynı kayıt yeri birden fazla bölümde: bölme hatalı.")
    if len(sets[0]) < 5:
        raise SystemExit("Çapraz doğrulama için en az 5 eğitim grubu gerekiyor.")


def _plain(value):
    """numpy sayılarını JSON'a yazılabilir Python sayılarına çevirir."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


def main() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
        _train()


def _train() -> None:
    try:
        data = load_feature_table()
    except FileNotFoundError as exc:
        raise SystemExit(
            "data/features/features.npz bulunamadı. "
            "Eğitimden önce özellik dosyasını bu konuma ekle."
        ) from exc

    X, y, groups, paths = data["X"], data["y"], data["groups"], data["paths"]
    train, val, test = group_split(groups)
    check_split(y, groups, train, val, test)
    labels = [c for c in CLASSES if c in set(y)]
    print(f"Bölme: eğitim {len(train)}, doğrulama {len(val)}, test {len(test)} kayıt "
          f"({len(np.unique(groups))} kayıt yeri; her yer tek bir bölümde)")

    # --- 1. Adayları ayarla ve doğrulama verisinde karşılaştır ----------------------
    searches, candidates = {}, {}
    for name, (pipeline, grid) in make_candidates().items():
        search = GridSearchCV(pipeline, grid, cv=GroupKFold(n_splits=5),
                              scoring="f1_macro", n_jobs=-1)
        start = time.perf_counter()
        search.fit(X[train], y[train], groups=groups[train])
        search_seconds = time.perf_counter() - start

        report = evaluate(search.best_estimator_, X[val], y[val])
        start = time.perf_counter()
        search.best_estimator_.predict_proba(X[val])
        ms_per_clip = 1000 * (time.perf_counter() - start) / len(val)

        searches[name] = search
        candidates[name] = {
            "model": MODEL_NAMES[name],
            "params": search.best_params_,
            "cv_macro_f1": search.best_score_,
            "val_macro_f1": report["macro avg"]["f1-score"],
            "val_accuracy": report["accuracy"],
            "val_f1": {c: report[c]["f1-score"] for c in labels},
            "search_seconds": search_seconds,
            "model_ms_per_clip": ms_per_clip,
        }
        print(f"{MODEL_NAMES[name]:<14} | çapraz doğrulama makro F1 {search.best_score_:.3f} | "
              f"doğrulama makro F1 {candidates[name]['val_macro_f1']:.3f} | "
              f"doğrulama doğruluğu {report['accuracy']:.3f}")

    winner = max(candidates, key=lambda n: candidates[n]["val_macro_f1"])
    val_model = searches[winner].best_estimator_  # yalnızca eğitim verisiyle eğitilmiş hâli

    train_val = np.concatenate((train, val))

    # --- 2. Düşük güven eşikleri: eğitim + doğrulamada çapraz doğrulama tahminleri ---
    # Yalnızca doğrulama verisi (yaklaşık 200 kayıt, birkaç kayıt yeri) çok az;
    # burada her kayıt, kendi yerini görmemiş bir modelle tahmin edilir.
    oof = cross_val_predict(clone(val_model), X[train_val], y[train_val], groups=groups[train_val],
                            cv=GroupKFold(n_splits=5), method="predict_proba", n_jobs=-1)
    thresholds = suggest_thresholds(oof, y[train_val], np.unique(y[train_val]))
    thresholds["n"] = int(len(train_val))
    familiarity = fit_familiarity(X[train_val], groups[train_val])

    # --- 3. Kazananı eğitim + doğrulama ile yeniden eğit, testte bir kez değerlendir -
    best_model = clone(val_model)
    best_model.fit(X[train_val], y[train_val])

    test_proba = best_model.predict_proba(X[test])
    test_pred = best_model.classes_[test_proba.argmax(axis=1)]
    test_conf = test_proba.max(axis=1)
    test_report = classification_report(y[test], test_pred, output_dict=True, zero_division=0)

    ordered = np.sort(test_proba, axis=1)
    sure = (ordered[:, -1] >= thresholds["min_confidence"]) & (
        ordered[:, -1] - ordered[:, -2] >= thresholds["min_margin"])
    familiar = distances(familiarity, X[test]) <= familiarity["limit"]
    sure &= familiar  # uygulamadaki gibi: tanınmayan ses hiçbir zaman "net" sayılmaz
    correct = test_pred == y[test]
    thresholds["test_coverage"] = float(sure.mean())
    thresholds["test_accuracy_sure"] = float(correct[sure].mean()) if sure.any() else float("nan")
    thresholds["test_accuracy_uncertain"] = (
        float(correct[~sure].mean()) if (~sure).any() else float("nan"))

    metrics = {
        "split": {"train": len(train), "val": len(val), "test": len(test),
                  "groups": int(len(np.unique(groups)))},
        "candidates": candidates,
        "winner": winner,
        "labels": labels,
        "test": test_report,
        "test_confusion": confusion(y[test], test_pred, labels).tolist(),
        "thresholds": thresholds,
        "familiarity": {"limit": familiarity["limit"], "coverage": familiarity["coverage"],
                        "test_unfamiliar": float((~familiar).mean())},
    }
    extra = {
        "model_name": MODEL_NAMES[winner],
        "accuracy": round(float(test_report["accuracy"]), 4),
        "macro_f1": round(float(test_report["macro avg"]["f1-score"]), 4),
        "n_test": int(len(test)),
        "sklearn_version": sklearn.__version__,
        "params": _plain(searches[winner].best_params_),
    }
    path = save_model_bundle(best_model, metrics=_plain(metrics), familiarity=familiarity, **extra)

    # --- 4. Dosya başına süre (kaydedilen modelle, uygulamadaki gibi) --------------
    files = [PROJECT_ROOT / p for p in paths[test][:TIMING_FILES]]
    files = [f for f in files if f.exists()]
    if files:
        metrics["seconds_per_file"] = time_inference(files, model_path=path)
        metrics["timed_files"] = len(files)
        path = save_model_bundle(best_model, metrics=_plain(metrics), familiarity=familiarity, **extra)

    # --- 5. Sonuç dosyaları -----------------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig = plot_confusion_matrix(y[test], test_pred, labels,
                                title=f"{MODEL_NAMES[winner]} · test verisi ({len(test)} kayıt)")
    fig.savefig(RESULTS_DIR / "karisiklik_matrisi.png", facecolor="white")

    wrong = misclassified(y[test], test_pred, paths[test], test_conf)
    with open(RESULTS_DIR / "yanlis_tahminler.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dosya", "gercek", "tahmin", "guven"])
        for row in wrong:
            writer.writerow([row["path"], CLASS_NAMES_TR[row["true"]],
                             CLASS_NAMES_TR[row["predicted"]], f"{row['confidence']:.2f}"])

    save_json(RESULTS_DIR / "sonuclar.json", _plain({**extra, "metrics": metrics,
                                                     "misclassified": wrong[:10]}))
    write_summary(RESULTS_DIR)

    print(f"Seçilen model: {MODEL_NAMES[winner]}")
    print(f"Test doğruluğu {test_report['accuracy']:.3f} | test makro F1 "
          f"{test_report['macro avg']['f1-score']:.3f} | yanlış tahmin {len(wrong)}/{len(test)}")
    print(f"Önerilen eşikler: MIN_CONFIDENCE={thresholds['min_confidence']:.2f}, "
          f"MIN_MARGIN={thresholds['min_margin']:.2f}")
    print(f"Tanınmayan ses sınırı {familiarity['limit']:.1f} | testte sınırı aşan "
          f"{(~familiar).sum()}/{len(test)} kayıt")
    print(f"Model kaydedildi: {path}")
    print(f"Sonuçlar: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
