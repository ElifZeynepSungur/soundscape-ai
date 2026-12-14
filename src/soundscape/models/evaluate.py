"""Model evaluation (owner: Person 2).

TODO(Person 2):
- ``evaluate``: accuracy, per-class precision / recall / F1 and macro F1
  (``classification_report(..., output_dict=True)``). Compare models on
  macro F1, not accuracy alone.
- ``plot_confusion_matrix``: ``ConfusionMatrixDisplay.from_predictions``,
  normalised by true class, Turkish class names from ``CLASS_NAMES_TR``.
- ``time_inference``: mean seconds per file INCLUDING feature extraction
  (``predict(path)["elapsed_seconds"]``).
- ``misclassified``: wrongly predicted test files, to listen to and discuss
  in the report (expect home/office and city_center/metro_station mix-ups).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import classification_report


def evaluate(pipeline: Any, X: np.ndarray, y: Sequence[str]) -> dict[str, Any]:
    y_pred = pipeline.predict(X)
    return classification_report(y, y_pred, output_dict=True, zero_division=0)

def plot_confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]):
    raise NotImplementedError("TODO(Person 2)")


def time_inference(paths: Sequence[str]) -> float:
    raise NotImplementedError("TODO(Person 2)")


def misclassified(y_true: Sequence[str], y_pred: Sequence[str], paths: Sequence[str]) -> list[dict]:
    raise NotImplementedError("TODO(Person 2)")
