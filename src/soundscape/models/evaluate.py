"""Modelin değerlendirilmesi (sorumlu: 2. kişi).

- ``evaluate``: doğruluk, sınıf başına kesinlik / duyarlılık / F1 ve makro F1
  (``classification_report(..., output_dict=True)``). Modeller yalnızca
  doğrulukla değil, makro F1 ile karşılaştırılır: az örnekli sınıflardaki
  hatalar da sonuca eşit ağırlıkla yansır.
- ``confusion`` / ``plot_confusion_matrix``: gerçek sınıfa göre
  normalleştirilmiş karışıklık matrisi, Türkçe sınıf adlarıyla.
- ``time_inference``: dosya başına ortalama süre; dosyayı okuma ve özellik
  çıkarma DAHİL, yani kullanıcının uygulamada beklediği süre.
- ``misclassified``: yanlış tahmin edilen dosyalar; raporda dinleyip
  tartışmak için (ev/ofis ve şehir merkezi/metro karışmaları beklenir).
- ``suggest_thresholds``: düşük güven uyarısının eşiklerini doğrulama
  verisine bakarak önerir.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, confusion_matrix

from soundscape.config import CLASS_NAMES_TR
from soundscape.models.predict import predict
from soundscape.report.plots import AXIS, INK, INK_2, SEQUENTIAL

# Uygulamadaki gibi açıktan koyuya tek renkli mavi ölçek.
_CMAP = LinearSegmentedColormap.from_list("soundscape_seq", SEQUENTIAL)


def evaluate(pipeline: Any, X: np.ndarray, y: Sequence[str]) -> dict[str, Any]:
    y_pred = pipeline.predict(X)
    return classification_report(y, y_pred, output_dict=True, zero_division=0)


def confusion(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    """Satırları gerçek sınıfa göre normalleştirilmiş matris: her satırın toplamı 1.

    ``m[i, j]``: gerçekte ``labels[i]`` olan kayıtların ne kadarının
    ``labels[j]`` diye tahmin edildiği. Köşegen, her sınıfın duyarlılığıdır.
    """
    return confusion_matrix(y_true, y_pred, labels=list(labels), normalize="true")


def plot_confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], title: str | None = None
) -> Figure:
    """Karışıklık matrisi grafiği: hücrede yüzde ve altında kayıt sayısı."""
    labels = list(labels)
    share = confusion(y_true, y_pred, labels)
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    names = [CLASS_NAMES_TR.get(c, c) for c in labels]

    fig = Figure(figsize=(6.4, 5.4), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.imshow(share, cmap=_CMAP, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if counts[i, j] == 0:  # boş hücre: sade bırak, dikkat dolu hücrelere gitsin
                ax.text(j, i, "–", ha="center", va="center", fontsize=9, color=AXIS)
                continue
            color = "white" if share[i, j] > 0.55 else INK
            ax.text(j, i - 0.08, f"%{share[i, j] * 100:.0f}", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)
            ax.text(j, i + 0.22, f"{counts[i, j]} kayıt", ha="center", va="center",
                    fontsize=6.5, color=color)
    ax.set_xticks(range(len(labels)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Modelin tahmini", color=INK_2)
    ax.set_ylabel("Gerçek ortam", color=INK_2)
    ax.tick_params(colors=INK, labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    return fig


def time_inference(paths: Sequence[str | Path], model_path: str | Path | None = None) -> float:
    """Dosya başına ortalama süre (saniye): okuma + özellik çıkarma + tahmin."""
    if not paths:
        raise ValueError("Süre ölçmek için en az bir dosya gerekir.")
    times = []
    for path in paths:
        start = time.perf_counter()
        predict(path, model_path=model_path)
        times.append(time.perf_counter() - start)
    return float(np.mean(times))


def misclassified(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    paths: Sequence[str],
    confidences: Sequence[float] | None = None,
) -> list[dict]:
    """Yanlış tahmin edilen dosyalar; güven verilirse en emin yanılgılar başta."""
    rows = []
    for i, (true, pred, path) in enumerate(zip(y_true, y_pred, paths)):
        if true != pred:
            row = {"path": str(path), "true": str(true), "predicted": str(pred)}
            if confidences is not None:
                row["confidence"] = round(float(confidences[i]), 4)
            rows.append(row)
    if confidences is not None:
        rows.sort(key=lambda r: -r["confidence"])
    return rows


def suggest_thresholds(
    proba: np.ndarray,
    y_true: Sequence[str],
    classes: Sequence[str],
    target_accuracy: float = 0.95,
) -> dict[str, float]:
    """Düşük güven uyarısı için ``MIN_CONFIDENCE`` ve ``MIN_MARGIN`` önerir.

    Bir tahmin, en yüksek olasılık ``min_confidence`` altında ya da ilk iki
    olasılığın farkı ``min_margin`` altında ise "belirsiz" sayılır. Uyarı
    çıkmayan tahminlerin doğruluğu en az ``target_accuracy`` olacak biçimde,
    en az tahmini belirsiz sayan eşik çifti seçilir. Hiçbir çift hedefe
    ulaşmazsa uyarı çıkmayan tahminlerin doğruluğu en yüksek olan seçilir.
    ``proba`` sütunları ``classes`` sırasındadır; en iyi sonuç için modelin
    görmediği verinin (ör. çapraz doğrulama) tahminleri kullanılmalı.
    """
    proba = np.asarray(proba, dtype=float)
    ordered = np.sort(proba, axis=1)
    top, margin = ordered[:, -1], ordered[:, -1] - ordered[:, -2]
    correct = np.asarray(classes)[proba.argmax(axis=1)] == np.asarray(y_true)

    candidates = []
    for c in np.round(np.arange(0.30, 0.801, 0.05), 2):
        for m in np.round(np.arange(0.10, 0.401, 0.05), 2):
            sure = (top >= c) & (margin >= m)
            if not sure.any():
                continue
            candidates.append({
                "min_confidence": float(c),
                "min_margin": float(m),
                "coverage": float(sure.mean()),
                "accuracy_sure": float(correct[sure].mean()),
                "accuracy_uncertain": float(correct[~sure].mean()) if (~sure).any() else float("nan"),
                "errors_flagged": float((~sure & ~correct).sum() / max((~correct).sum(), 1)),
            })
    reached = [r for r in candidates if r["accuracy_sure"] >= target_accuracy]
    if reached:
        return max(reached, key=lambda r: (r["coverage"], -r["min_confidence"], -r["min_margin"]))
    return max(candidates, key=lambda r: (r["accuracy_sure"], r["coverage"]))
