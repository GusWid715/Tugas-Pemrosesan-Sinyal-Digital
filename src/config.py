from pathlib import Path

# Konfigurasi path utama proyek berbasis lokasi file config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EVAL_DIR = RESULTS_DIR / "evaluation"
EVAL_FIGURES_DIR = EVAL_DIR / "figures"

# Konfigurasi umum dan pembagian data
RANDOM_STATE = 42
CLASSES = ["Hiburan", "Upacara"]
TEST_SIZE = 0.2

# Konfigurasi audio dan prapemrosesan
SR_TARGET = 22050
DURASI = 30.0
TARGET_LENGTH = int(SR_TARGET * DURASI)
PRE_EMPHASIS_COEF = 0.95

# Konfigurasi ekstraksi fitur jalur paralel
FRAME_LENGTH = 882
N_FFT = 882
HOP_LENGTH = 441
WINDOW_TYPE = "hamming"
N_MELS = 26
N_MFCC = 13

# Konfigurasi augmentasi khusus data latih
GAUSSIAN_NOISE_MEAN = 0.0
NOISE_AMP = 0.005
STRETCH_RATES = [0.8, 1.2]

# Konfigurasi pemodelan dan hyperparameter tuning pada Pipeline
CV_FOLDS = 10
RF_MAX_FEATURES = "sqrt"
CV_SCORING = "f1_macro"
RF_PARAM_GRID = {
    "rf__n_estimators": [100, 300],
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_leaf": [1, 5],
}
