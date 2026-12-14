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
4. Adaylar doğrulama verisinde karşılaştırılır: makro F1, karışıklık matrisi,
   tahmin süresi (bkz. ``evaluate.py``).
5. Kazanan model eğitim + doğrulama verisiyle yeniden eğitilir, test
   verisinde YALNIZCA BİR KEZ değerlendirilir, sonra
   ``save_model_bundle(best, metrics=..., params=...)`` ile kaydedilir.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from soundscape.data.features_table import load_feature_table
from soundscape.models.evaluate import evaluate
from soundscape.models.predict import save_model_bundle

RANDOM_STATE = 42


def make_candidates() -> dict[str, tuple[Pipeline, dict]]:
    """Başlangıç için model hatları (pipeline) ve arama ızgaraları; istediğiniz gibi değiştirin.

    Ölçekleyiciyi (scaler) her zaman pipeline'ın İÇİNDE tutun: böylece
    kaydedilen model uygulamada da tam olarak aynı ölçeklemeyi uygular.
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
    veriden doğrulama. Her sınıfın her kümede bulunduğu ``main`` içinde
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


def main() -> None:
    try:
        data = load_feature_table()
    except FileNotFoundError as exc:
        raise SystemExit(
            "data/features/features.npz bulunamadı. "
            "Eğitimden önce özellik dosyasını bu konuma ekle."
        ) from exc

    X, y, groups = data["X"], data["y"], data["groups"]
    train, val, test = group_split(groups)
    classes = set(y)

    for split_name, indices in (
        ("eğitim", train),
        ("doğrulama", val),
        ("test", test),
    ):
        missing = classes - set(y[indices])
        if missing:
            raise SystemExit(
                f"{split_name} bölümünde eksik sınıflar: {', '.join(sorted(missing))}"
            )

    if len(np.unique(groups[train])) < 5:
        raise SystemExit("Çapraz doğrulama için en az 5 eğitim grubu gerekiyor.")

    results = []
    for name, (pipeline, grid) in make_candidates().items():
        search = GridSearchCV(
            pipeline, grid, cv=GroupKFold(n_splits=5), scoring="f1_macro"
        )
        search.fit(X[train], y[train], groups=groups[train])

        report = evaluate(search.best_estimator_, X[val], y[val])
        score = report["macro avg"]["f1-score"]
        print(f"{name} | Doğrulama macro F1: {score:.3f}")
        results.append((name, score, search))

    winner_name, val_score, winner = max(results, key=lambda result: result[1])
    train_val = np.concatenate((train, val))
    best_model = winner.best_estimator_
    best_model.fit(X[train_val], y[train_val])

    test_report = evaluate(best_model, X[test], y[test])
    test_score = test_report["macro avg"]["f1-score"]
    path = save_model_bundle(
        best_model,
        name=winner_name,
        params=winner.best_params_,
        metrics={"validation_macro_f1": val_score, "test": test_report},
    )

    print(f"Seçilen model: {winner_name}")
    print(f"Test macro F1: {test_score:.3f}")
    print(f"Model kaydedildi: {path}")

if __name__ == "__main__":
    main()
