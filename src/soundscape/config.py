"""Project-wide constants. Single source of truth for every module.

Change a value here, never hard-code it elsewhere: the training code and the
app must always agree on sample rate, clip length and class names.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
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

# --- Audio -------------------------------------------------------------------
SAMPLE_RATE = 22_050  # Hz, every file is resampled to this
CLIP_SECONDS = 10.0  # analysis window; TUT clips are already 10 s
MIN_SECONDS = 1.0  # shorter files are rejected
SILENCE_PEAK = 1e-4  # peak amplitude below this counts as silence

SUPPORTED_EXTENSIONS = ("wav", "mp3", "flac", "ogg")

# --- Classes -----------------------------------------------------------------
# Internal labels match the TUT Acoustic Scenes 2017 scene labels.
CLASSES = ["city_center", "forest_path", "office", "home", "metro_station"]

CLASS_NAMES_TR = {
    "city_center": "Şehir merkezi / cadde",
    "forest_path": "Orman / doğa",
    "office": "Ofis",
    "home": "Ev",
    "metro_station": "Metro istasyonu",
}

# --- Low-confidence warning --------------------------------------------------
# TODO(Person 2): tune both on the validation set.
MIN_CONFIDENCE = 0.50  # top probability below this -> uncertain
MIN_MARGIN = 0.15  # top-1 minus top-2 below this -> uncertain
