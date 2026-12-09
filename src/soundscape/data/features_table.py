"""Özellik tablosu: 1. kişinin 2. kişiye teslim ettiği dosya.

SÖZLEŞME: ``data/features/features.npz`` şunları içerir:

    X               float32 (kayıt sayısı, FEATURE_DIM)  özellik vektörleri
    y               str     (kayıt sayısı,)   sınıf etiketi
    groups          str     (kayıt sayısı,)   kayıt yeri, gruplu bölme için
    folds           int     (kayıt sayısı,)   resmî DCASE test katmanı 1-4 (0 = bilinmiyor)
    paths           str     (kayıt sayısı,)   işlenmiş dosya, hata analizi için
    feature_names   str     (FEATURE_DIM,)    özellik adları
    feature_version str     tek değer         özellik sürümü

Dosya küçüktür (birkaç MB): ses dosyaları yerine bunu 2. kişiyle paylaşın.

Çalıştırma:  python -m soundscape.data.features_table      (soundscape.data.organize'dan sonra)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from soundscape.audio.features import FEATURE_DIM, FEATURE_VERSION, extract_features, feature_names
from soundscape.audio.preprocess import load_audio
from soundscape.config import FEATURES_PATH, MANIFEST_PATH
from soundscape.data.organize import from_manifest_path


def save_feature_table(
    X: np.ndarray,
    y: Sequence[str],
    groups: Sequence[str],
    paths: Sequence[str],
    out_path: str | Path = FEATURES_PATH,
    folds: Sequence[int] | None = None,
) -> Path:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
        raise ValueError(f"X'in boyutu (n, {FEATURE_DIM}) olmalı, gelen: {X.shape}")
    if not len(y) == len(groups) == len(paths) == len(X):
        raise ValueError("X, y, groups ve paths aynı uzunlukta olmalı")
    folds = np.zeros(len(X), dtype=int) if folds is None else np.asarray(folds, dtype=int)
    if len(folds) != len(X):
        raise ValueError("folds, X ile aynı uzunlukta olmalı")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X,
        y=np.asarray(y, dtype=str),
        groups=np.asarray(groups, dtype=str),
        folds=folds,
        paths=np.asarray(paths, dtype=str),
        feature_names=np.asarray(feature_names(), dtype=str),
        feature_version=np.asarray(FEATURE_VERSION),
    )
    return out_path


def load_feature_table(path: str | Path = FEATURES_PATH) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        table = {k: d[k] for k in d.files}
    version = str(table["feature_version"])
    if version != FEATURE_VERSION:
        raise ValueError(
            f"Özellik tablosu '{version}' sürümünde ama kod '{FEATURE_VERSION}' sürümünde. Tabloyu yeniden oluşturun."
        )
    return table


def _features_for(path: str) -> np.ndarray:
    y, sr = load_audio(from_manifest_path(path))
    return extract_features(y, sr)


def build_feature_table(
    manifest_path: str | Path = MANIFEST_PATH,
    out_path: str | Path = FEATURES_PATH,
    n_jobs: int = -1,
) -> Path:
    """Manifest'te durumu "ok" olan her kayıt için ``extract_features`` çalıştırır (paralel)."""
    manifest = pd.read_csv(manifest_path)
    ok = manifest[manifest["status"] == "ok"].reset_index(drop=True)
    if ok.empty:
        raise ValueError(f"{manifest_path} içinde kullanılabilir kayıt yok")
    print(f"{len(ok)} kayıttan özellik çıkarılıyor...", flush=True)
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_features_for)(p) for p in ok["path"])
    out = save_feature_table(
        np.vstack(rows), ok["label"].tolist(), ok["group_id"].astype(str).tolist(),
        ok["path"].tolist(), out_path=out_path, folds=ok["fold"].tolist(),
    )
    print(f"{len(ok)} x {FEATURE_DIM} özellik kaydedildi -> {out}", flush=True)
    return out


if __name__ == "__main__":
    build_feature_table()
