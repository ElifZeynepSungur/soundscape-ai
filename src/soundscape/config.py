"""Projenin ortak sabitleri. Bütün modüller değerleri buradan okur.

Bir değeri değiştirmek gerekirse yalnızca burada değiştirin, başka bir yere
elle yazmayın: eğitim kodu ile uygulama örnekleme hızı, pencere uzunluğu ve
sınıf adları konusunda her zaman aynı değerleri kullanmalı.
"""

from pathlib import Path

# --- Klasörler ve dosya yolları ----------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TUT_DIR = RAW_DIR / "TUT-acoustic-scenes-2017-development"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
FEATURES_PATH = FEATURES_DIR / "features.npz"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.joblib"
RESULTS_DIR = PROJECT_ROOT / "docs" / "sonuclar"  # eğitimin ürettiği tablolar ve grafikler

# --- Ses ---------------------------------------------------------------------
SAMPLE_RATE = 22_050  # Hz; her dosya bu örnekleme hızına çevrilir
CLIP_SECONDS = 10.0  # analiz penceresi; TUT kayıtları zaten 10 saniyelik
MIN_SECONDS = 1.0  # bundan kısa dosyalar reddedilir
SILENCE_PEAK = 1e-4  # tepe genliği bunun altındaysa kayıt sessiz sayılır

SUPPORTED_EXTENSIONS = ("wav", "mp3", "flac", "ogg")

# --- Sınıflar ----------------------------------------------------------------
# Koddaki etiketler TUT Acoustic Scenes 2017 veri setindeki ortam etiketleriyle aynı.
CLASSES = ["city_center", "forest_path", "office", "home", "metro_station"]

CLASS_NAMES_TR = {
    "city_center": "Şehir merkezi / cadde",
    "forest_path": "Orman / doğa",
    "office": "Ofis",
    "home": "Ev",
    "metro_station": "Metro istasyonu",
}

# --- Düşük güven uyarısı -----------------------------------------------------
# Eğitim + doğrulama verisinin çapraz doğrulama tahminlerinden seçildi (bkz.
# docs/sonuclar/ozet.md): uyarı çıkmayan tahminlerin en az %95'i doğru olacak
# biçimde en az uyarı. Testte tahminlerin %88'inde uyarı çıkmadı ve bunların
# %99'u doğruydu. Model yeniden eğitilince train.py yeni öneriyi yazdırır.
MIN_CONFIDENCE = 0.80  # en yüksek olasılık bunun altındaysa -> belirsiz
MIN_MARGIN = 0.10  # 1. ile 2. olasılığın farkı bunun altındaysa -> belirsiz

# Tanınmayan ses sınırı: görülmemiş yerlerdeki gerçek kayıtların bu kadarı
# "tanıdık" sayılır, daha uzaktakiler için ortam söylenmez (models/familiarity.py).
FAMILIAR_COVERAGE = 0.95
