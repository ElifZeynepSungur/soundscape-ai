"""Tahmin motoru (sorumlu: 2. kişi; 3. kişinin uygulaması kullanır).

SÖZLEŞME: ``predict`` / ``predict_signal`` şunu döndürür:

    {
        "label": "office",                      # koddaki sınıf etiketi
        "confidence": 0.81,                     # o etiketin olasılığı (güven)
        "probabilities": {"office": 0.81, ...}, # her sınıfın olasılığı, toplamı 1
        "uncertain": False,                     # düşük güven uyarısı (tanınmayan seste de True)
        "unfamiliar": False,                    # eğitim kayıtlarına benzemiyor: "label" güvenilir değil
        "distance_ratio": 0.7,                  # eğitim kayıtlarına uzaklık / sınır; ölçülemezse None
        "is_demo": False,                       # model eğitilene kadar True
        "n_clips": 3,                           # incelenen 10 sn'lik pencere sayısı
        "clip_probabilities": [[...], ...],     # her pencerenin olasılıkları, zaman çizelgesi için
        "elapsed_seconds": 0.42,                # özellik çıkarma + tahmin süresi
    }

``models/best_model.joblib`` oluşana kadar DemoModel, her seferinde aynı çıkan
rastgele görünümlü skorlar verir; böylece uygulama model beklenmeden
geliştirilip test edilebilir.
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
from soundscape.models.familiarity import distances


# --- Model dosyasını kaydetme ve yükleme --------------------------------------
def save_model_bundle(pipeline: Any, path: str | Path = DEFAULT_MODEL_PATH, **extra: Any) -> Path:
    """Eğitilmiş bir scikit-learn pipeline'ını (ölçekleyici İÇİNDE) bağlam bilgileriyle kaydeder.

    Sınıf sırası ``pipeline.classes_`` içinden alınır; böylece her zaman
    ``predict_proba`` sütunlarıyla aynı olur. ``extra`` ile örneğin başarı
    ölçüleri ya da parametreler de eklenebilir.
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
    """Model dosyasını yükler; başka özelliklerle eğitilmişse reddeder."""
    bundle = joblib.load(path)
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"Modelin özellik sürümü '{bundle.get('feature_version')}', kodun özellik "
            f"sürümü '{FEATURE_VERSION}' ile uyuşmuyor. Modeli yeniden eğitin."
        )
    return bundle


@lru_cache(maxsize=4)
def _load_cached(path_str: str, _mtime: float) -> dict[str, Any]:
    return load_model_bundle(path_str)  # değişiklik zamanı anahtarda -> yeniden eğitilince model yeniden yüklenir


class DemoModel:
    """Gerçek model eğitilene kadar onun yerine geçer. Skorlar anlamlı DEĞİLDİR."""

    classes_ = list(CLASSES)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        rows = []
        for row in np.asarray(X, dtype=np.float32):
            seed = int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:8], "little")
            rows.append(np.random.default_rng(seed).dirichlet(np.ones(len(self.classes_))))
        return np.array(rows)


def get_model(model_path: str | Path | None = None) -> tuple[Any, list[str], bool]:
    """``(model, sınıflar, demo_mu)`` döndürür."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        return DemoModel(), list(CLASSES), True
    bundle = _load_cached(str(path), path.stat().st_mtime)
    return bundle["pipeline"], bundle["classes"], False


def model_info(model_path: str | Path | None = None) -> dict[str, Any]:
    """Uygulamanın model hakkında gösterdiği bilgiler (pipeline'ın kendisi hariç).

    Her zaman ``is_demo``, ``path`` ve ``version`` (dosya değişince değişir)
    döner; eğitilmiş bir model için ayrıca ``classes`` ve model dosyasındaki
    kısa açıklayıcı ek bilgiler, örneğin ``save_model_bundle(pipe,
    model_name="SVM", accuracy=0.91)``. Başka özelliklerle eğitilmiş bir
    model için ``ValueError`` fırlatır.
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


def model_metrics(model_path: str | Path | None = None) -> dict[str, Any]:
    """Eğitimde model dosyasına yazılan başarı ölçüleri (bkz. ``train.py``).

    Demo modunda ya da ölçü kaydedilmemişse boş sözlük döner.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        return {}
    metrics = _load_cached(str(path), path.stat().st_mtime).get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _distance_ratio(X: np.ndarray, model_path: str | Path | None) -> float | None:
    """Pencerelerin eğitim kayıtlarına ortanca uzaklığının sınıra oranı; 1'den büyükse ses tanınmıyor.

    Demo modunda ve bu kontrol eklenmeden önce kaydedilmiş modellerde ``None``.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        return None
    familiarity = _load_cached(str(path), path.stat().st_mtime).get("familiarity")
    if not familiarity:
        return None
    return float(np.median(distances(familiarity, X)) / familiarity["limit"])


# --- Tahmin -------------------------------------------------------------------
def is_uncertain(
    probabilities: dict[str, float],
    min_confidence: float = MIN_CONFIDENCE,
    min_margin: float = MIN_MARGIN,
) -> bool:
    """Düşük güven: en yüksek skor çok düşük ya da ilk iki skor birbirine çok yakın."""
    top = sorted(probabilities.values(), reverse=True)
    margin = top[0] - (top[1] if len(top) > 1 else 0.0)
    return top[0] < min_confidence or margin < min_margin


def predict_signal(
    y: np.ndarray, sr: int, model_path: str | Path | None = None
) -> dict[str, Any]:
    """Daha önce yüklenmiş bir sinyalin ortamını tahmin eder (bkz. modül açıklaması)."""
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
    ratio = _distance_ratio(X, model_path)
    unfamiliar = ratio is not None and ratio > 1
    return {
        "label": label,
        "confidence": probabilities[label],
        "probabilities": probabilities,
        "uncertain": unfamiliar or is_uncertain(probabilities),
        "unfamiliar": unfamiliar,
        "distance_ratio": ratio,
        "is_demo": is_demo,
        "n_clips": len(clips),
        "clip_probabilities": clip_probs.tolist(),
        "elapsed_seconds": time.perf_counter() - start,
    }


def predict(path: str | Path, model_path: str | Path | None = None) -> dict[str, Any]:
    """Bir dosyayı yükler ve ortamını tahmin eder. Bozuk dosyalarda ``AudioError`` fırlatır."""
    y, sr = load_audio(path)
    return predict_signal(y, sr, model_path)
