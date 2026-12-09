"""Prediction engine (owner: Person 2, used by Person 3's app).

CONTRACT: ``predict`` / ``predict_signal`` return

    {
        "label": "office",                      # internal class label
        "confidence": 0.81,                     # probability of that label
        "probabilities": {"office": 0.81, ...}, # every class, sums to 1
        "uncertain": False,                     # low-confidence warning
        "is_demo": False,                       # True until a model is trained
        "n_clips": 3,                           # 10 s windows analysed
        "clip_probabilities": [[...], ...],     # per window, for a timeline
        "elapsed_seconds": 0.42,                # feature extraction + inference
    }

Until ``models/best_model.joblib`` exists, a DemoModel returns repeatable
pseudo-random scores so the app can be built and tested in parallel.
"""

from __future__ import annotations

import hashlib
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import librosa
import numpy as np

from soundscape.audio.features import FEATURE_VERSION, extract_features
from soundscape.audio.preprocess import load_audio, split_into_clips
from soundscape.config import (
    CLASSES,
    DEFAULT_MODEL_PATH,
    MIN_CONFIDENCE,
    MIN_MARGIN,
    SAMPLE_RATE,
)


# --- Model bundle I/O ----------------------------------------------------------
def save_model_bundle(pipeline: Any, path: str | Path = DEFAULT_MODEL_PATH, **extra: Any) -> Path:
    """Save a fitted scikit-learn pipeline (scaler INSIDE it) with its context.

    Class order is taken from ``pipeline.classes_`` so it always matches the
    columns of ``predict_proba``. ``extra`` can hold e.g. metrics or params.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "classes": [str(c) for c in pipeline.classes_],
        "feature_version": FEATURE_VERSION,
        "sample_rate": SAMPLE_RATE,
        **extra,
    }
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load a bundle and refuse it if it was trained on other features."""
    bundle = joblib.load(path)
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"Model features '{bundle.get('feature_version')}' do not match "
            f"code features '{FEATURE_VERSION}'. Retrain the model."
        )
    return bundle


@lru_cache(maxsize=4)
def _load_cached(path_str: str, _mtime: float) -> dict[str, Any]:
    return load_model_bundle(path_str)  # mtime in the key -> reload after retraining


class DemoModel:
    """Stand-in until a real model is trained. Scores are NOT meaningful."""

    classes_ = list(CLASSES)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        rows = []
        for row in np.asarray(X, dtype=np.float32):
            seed = int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:8], "little")
            rows.append(np.random.default_rng(seed).dirichlet(np.ones(len(self.classes_))))
        return np.array(rows)


def get_model(model_path: str | Path | None = None) -> tuple[Any, list[str], bool]:
    """Return ``(model, classes, is_demo)``."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        return DemoModel(), list(CLASSES), True
    bundle = _load_cached(str(path), path.stat().st_mtime)
    return bundle["pipeline"], bundle["classes"], False


def model_info(model_path: str | Path | None = None) -> dict[str, Any]:
    """What the app shows about the model, without the pipeline itself.

    ``is_demo``, ``path`` and ``version`` (changes when the file is replaced)
    always; for a trained model also ``classes`` and the bundle's short
    descriptive extras, e.g. ``save_model_bundle(pipe, model_name="SVM",
    accuracy=0.91)``. Raises ``ValueError`` for a model trained on other
    features.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        return {"is_demo": True, "path": str(path), "version": "demo"}
    mtime = path.stat().st_mtime
    bundle = _load_cached(str(path), mtime)
    info: dict[str, Any] = {
        "is_demo": False,
        "path": str(path),
        "version": f"{mtime:.0f}",
        "classes": list(bundle["classes"]),
    }
    for key, value in bundle.items():
        if key not in info and isinstance(value, (str, int, float, bool)):
            info[key] = value
    return info


# --- Prediction ----------------------------------------------------------------
def is_uncertain(
    probabilities: dict[str, float],
    min_confidence: float = MIN_CONFIDENCE,
    min_margin: float = MIN_MARGIN,
) -> bool:
    """Low confidence: top score too low, or top two too close."""
    top = sorted(probabilities.values(), reverse=True)
    margin = top[0] - (top[1] if len(top) > 1 else 0.0)
    return top[0] < min_confidence or margin < min_margin


def predict_signal(
    y: np.ndarray, sr: int, model_path: str | Path | None = None
) -> dict[str, Any]:
    """Predict the scene of an already loaded signal (see module docstring)."""
    start = time.perf_counter()
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    model, classes, is_demo = get_model(model_path)
    clips = split_into_clips(y, sr)
    X = np.vstack([extract_features(c, sr) for c in clips])
    clip_probs = np.asarray(model.predict_proba(X))
    mean_probs = clip_probs.mean(axis=0)

    probabilities = {c: float(p) for c, p in zip(classes, mean_probs)}
    label = max(probabilities, key=probabilities.__getitem__)
    return {
        "label": label,
        "confidence": probabilities[label],
        "probabilities": probabilities,
        "uncertain": is_uncertain(probabilities),
        "is_demo": is_demo,
        "n_clips": len(clips),
        "clip_probabilities": clip_probs.tolist(),
        "elapsed_seconds": time.perf_counter() - start,
    }


def predict(path: str | Path, model_path: str | Path | None = None) -> dict[str, Any]:
    """Load a file and predict its scene. Raises ``AudioError`` for bad files."""
    y, sr = load_audio(path)
    return predict_signal(y, sr, model_path)
