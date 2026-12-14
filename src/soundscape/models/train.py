"""Model training and comparison (owner: Person 2).

Run:  python -m soundscape.models.train

Steps:
1. ``data = load_feature_table()`` gives X, y, groups.
2. Split train / validation / test BY GROUP (recording location), never
   randomly: a random split puts pieces of the same recording on both sides
   and reports a falsely high accuracy.
3. Tune each candidate from ``make_candidates()`` with
   ``GridSearchCV(cv=GroupKFold(5), scoring="f1_macro")``, passing
   ``groups=`` to ``fit``.
4. Compare candidates on validation: macro F1, confusion matrix, inference
   time (see ``evaluate.py``).
5. Refit the winner on train + validation, evaluate ONCE on test, then
   ``save_model_bundle(best, metrics=..., params=...)``.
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
    """Starting pipelines and search grids; adjust freely.

    Keep any scaler INSIDE the pipeline: the saved model then applies exactly
    the same scaling in the app.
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
    indices = np.arange(len(groups))

    test_split = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    remaining, test = next(test_split.split(indices, groups=groups))

    # Validation size is relative to the data left after the test split.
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
