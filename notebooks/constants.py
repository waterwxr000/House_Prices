from pathlib import Path


PROJECT_ROOT = Path("/home/wang/House_Prices")
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

TRAIN_PATH = DATA_RAW / "train.csv"
TEST_PATH = DATA_RAW / "test.csv"
SUB_PATH = DATA_RAW / "sample_submission.csv"
