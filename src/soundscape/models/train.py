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
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
    groups: np.ndarray, val_size: float = 0.15, test_size: float = 0.15, seed: int = RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices ``(train, val, test)`` with no group in more than one set.

    TODO(Person 2): two ``GroupShuffleSplit`` passes; assert the three group
    sets are disjoint and every class appears in each set.
    """
    raise NotImplementedError("TODO(Person 2)")


def main() -> None:
    raise NotImplementedError("TODO(Person 2): implement the steps in the module docstring.")


if __name__ == "__main__":
    main()
