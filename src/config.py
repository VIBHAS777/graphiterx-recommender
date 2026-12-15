"""Central configuration for GraphiteRx three-generation recommender system."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "graphiterx_master_dataset.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RUNTIME_DB_PATH = BASE_DIR / "data" / "runtime.db"

# Chronological split boundaries (strictly time-ordered, zero leakage)
TRAIN_END_DATE = "2024-12-31"
VAL_START_DATE = "2025-01-01"
VAL_END_DATE = "2025-12-31"
TEST_START_DATE = "2026-01-01"
TEST_END_DATE = "2026-12-31"

# Illustrative starting weights from Playbook Section 1 (page 2)
EVENT_WEIGHTS = {
    "view": 1.0,
    "search_result_click": 2.0,
    "cart_add": 3.0,
    "purchase": 5.0,
}

# LightGBM LambdaMART relevance labels from Playbook Section 3 (page 4)
LGBM_RELEVANCE_LABELS = {
    "purchase": 3,
    "cart_add": 2,
    "search_result_click": 1,
    "view": 1,
}

# Exponential time decay half-life in days
DECAY_HALF_LIFE_DAYS = 180.0

# Approach A weighted baseline coefficients (Playbook Section 2, page 3)
HYBRID_WEIGHTS = {
    "cf": 0.5,
    "content": 0.3,
    "recency": 0.2,
}

DEFAULT_TOP_K = 10
RANDOM_SEED = 42
