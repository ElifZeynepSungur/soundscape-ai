"""Tanınmayan ses kontrolü (sorumlu: 2. kişi).

Model yalnızca beş ortam bilir ve her kayda bu beşinden birini söylemek
zorundadır. RBF çekirdekli SVM, eğitim kayıtlarının hiçbirine benzemeyen her
sese aynı cevabı, üstelik yüksek olasılıkla verir: bir düdük sesi de yüksek
sesli bir kuş kaydı da "Ev, %95" çıkıyordu. Olasılık bu durumu göstermez.

Bu yüzden kaydın, ölçeklenmiş özellik uzayında en yakın eğitim kaydına
uzaklığına bakılır. Sınır, çapraz doğrulamayla seçilir: modelin görmediği
yerlerde çekilmiş gerçek kayıtların %95'i bu sınırın altında kalır.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from soundscape.config import FAMILIAR_COVERAGE


def _reference(X: np.ndarray) -> dict[str, np.ndarray]:
    scaler = StandardScaler().fit(X)
    return {
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "reference": scaler.transform(X).astype(np.float32),
    }


def distances(familiarity: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Her satırın en yakın eğitim kaydına uzaklığı."""
    Z = (np.asarray(X) - familiarity["mean"]) / familiarity["scale"]
    return cdist(Z, familiarity["reference"]).min(axis=1)


def fit_familiarity(
    X: np.ndarray, groups: np.ndarray, coverage: float = FAMILIAR_COVERAGE, n_splits: int = 5
) -> dict[str, Any]:
    """Eğitim kayıtlarını ve uzaklık sınırını model dosyasına yazılacak biçimde döndürür.

    Her kaydın uzaklığı, kendi kayıt yeri çıkarılmış veriye göre ölçülür;
    yoksa aynı yerin komşu parçaları sınırı yapay olarak küçültürdü.
    """
    X = np.asarray(X)
    held_out = np.empty(len(X))
    for seen, unseen in GroupKFold(n_splits=n_splits).split(X, groups=groups):
        held_out[unseen] = distances(_reference(X[seen]), X[unseen])
    return {**_reference(X), "limit": float(np.quantile(held_out, coverage)), "coverage": coverage}
