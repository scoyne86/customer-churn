from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


def get_raw_data_path(filename: str) -> Path:
    return RAW_DATA_DIR / filename


def get_processed_data_path(filename: str) -> Path:
    return PROCESSED_DATA_DIR / filename
