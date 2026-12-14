"""Modelin değerlendirilmesi (sorumlu: 2. kişi).

YAPILACAK (2. kişi):
- ``evaluate``: doğruluk, sınıf başına kesinlik / duyarlılık / F1 ve makro F1
  (``classification_report(..., output_dict=True)``). Modelleri yalnızca
  doğrulukla değil, makro F1 ile karşılaştırın.
- ``plot_confusion_matrix``: ``ConfusionMatrixDisplay.from_predictions``,
  gerçek sınıfa göre normalleştirilmiş, ``CLASS_NAMES_TR`` ile Türkçe sınıf adları.
- ``time_inference``: dosya başına ortalama süre, özellik çıkarma DAHİL
  (``predict(path)["elapsed_seconds"]``).
- ``misclassified``: yanlış tahmin edilen test dosyaları; raporda dinleyip
  tartışmak için (ev/ofis ve şehir merkezi/metro karışmaları beklenir).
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
    raise NotImplementedError("YAPILACAK (2. kişi)")


def time_inference(paths: Sequence[str]) -> float:
    raise NotImplementedError("YAPILACAK (2. kişi)")


def misclassified(y_true: Sequence[str], y_pred: Sequence[str], paths: Sequence[str]) -> list[dict]:
    raise NotImplementedError("YAPILACAK (2. kişi)")
