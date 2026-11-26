"""
Project-wide constants for the resume–job fit classifier.

All random seeds are fixed at 42 for reproducibility.
Paths are relative to the project root (parent of src/).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Hugging Face dataset (cached under DATA_DIR)
HF_DATASET_NAME = "cnamuangtoun/resume-job-description-fit"
DATASET_CACHE_DIR = DATA_DIR / "hf_cache"

# Embedding cache files
EMBEDDING_CACHE_TRAIN = DATA_DIR / "embeddings_train.npz"
EMBEDDING_CACHE_TEST = DATA_DIR / "embeddings_test.npz"

# Saved model / artefacts
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.joblib"
BASELINE_PATH = MODELS_DIR / "baseline.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
SCALER_PATH = MODELS_DIR / "pair_feature_scaler.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
TRAIN_ARTEFACTS_PATH = MODELS_DIR / "train_artefacts.joblib"

# Reports
METRICS_CSV = REPORTS_DIR / "metrics.csv"
METRICS_JSON = REPORTS_DIR / "metrics.json"
ERRORS_CSV = REPORTS_DIR / "misclassified.csv"
SWAP_TEST_JSON = REPORTS_DIR / "swap_test.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Labels (ordered from least to most fit)
# ---------------------------------------------------------------------------
LABELS = ["No Fit", "Potential Fit", "Good Fit"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

# ---------------------------------------------------------------------------
# Text / embedding settings
# ---------------------------------------------------------------------------
# all-MiniLM-L6-v2 truncates at 256 word pieces; we chunk by words instead.
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 30
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32

# TF-IDF settings
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
TOP_JD_TERMS = 20  # for pair features and explanation

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
CV_FOLDS = 5
SUCCESS_MARGIN = 0.05  # selected model must beat baseline by this much macro F1

# Ensure output directories exist
for _dir in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
