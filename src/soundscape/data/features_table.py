"""Feature table: the hand-off file from Person 1 to Person 2.

CONTRACT: ``data/features/features.npz`` holds

    X               float32 (n_clips, FEATURE_DIM)
    y               str     (n_clips,)   class label
    groups          str     (n_clips,)   recording location, for group splits
    folds           int     (n_clips,)   official DCASE test fold 1-4 (0 = unknown)
    paths           str     (n_clips,)   processed file, for error analysis
    feature_names   str     (FEATURE_DIM,)
    feature_version str     scalar

The file is small (a few MB): share it with Person 2 instead of the audio.

Run:  python -m soundscape.data.features_table      (after soundscape.data.organize)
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
        raise ValueError(f"X must have shape (n, {FEATURE_DIM}), got {X.shape}")
    if not len(y) == len(groups) == len(paths) == len(X):
        raise ValueError("X, y, groups and paths must have the same length")
    folds = np.zeros(len(X), dtype=int) if folds is None else np.asarray(folds, dtype=int)
    if len(folds) != len(X):
        raise ValueError("folds must have the same length as X")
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
            f"Feature table is '{version}' but code is '{FEATURE_VERSION}'. Rebuild it."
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
    """Run ``extract_features`` on every manifest row with status "ok" (in parallel)."""
    manifest = pd.read_csv(manifest_path)
    ok = manifest[manifest["status"] == "ok"].reset_index(drop=True)
    if ok.empty:
        raise ValueError(f"no usable clips in {manifest_path}")
    print(f"extracting features from {len(ok)} clips...", flush=True)
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_features_for)(p) for p in ok["path"])
    out = save_feature_table(
        np.vstack(rows), ok["label"].tolist(), ok["group_id"].astype(str).tolist(),
        ok["path"].tolist(), out_path=out_path, folds=ok["fold"].tolist(),
    )
    print(f"saved {len(ok)} x {FEATURE_DIM} features -> {out}", flush=True)
    return out


if __name__ == "__main__":
    build_feature_table()
