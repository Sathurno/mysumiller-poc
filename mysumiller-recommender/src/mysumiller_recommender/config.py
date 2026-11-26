import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"
DUCKDB_TEMP_DIR = DATA_DIR / "interim" / "duckdb_tmp"

DATA_PIPELINE_RAW_DIR = (
    PROJECT_ROOT.parent / "data-pipeline" / "data" / "raw"
)
WINE_FILE_NAME = "XWines_Full_100K_wines.csv"
RATINGS_FILE_NAME = "XWines_Full_21M_ratings.csv"


def resolve_source_file(file_name: str) -> Path:
    configured_raw_dir = os.environ.get("MYSUMILLER_RAW_DIR")
    candidates = []
    if configured_raw_dir:
        candidates.append(Path(configured_raw_dir) / file_name)
    candidates.extend((RAW_DIR / file_name, DATA_PIPELINE_RAW_DIR / file_name))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not find {file_name}. Searched: {searched}. "
        "Set MYSUMILLER_RAW_DIR to the local source-data directory."
    )


def sql_path(path: Path) -> str:
    resolved = str(path.resolve()).replace("\\", "/").replace("'", "''")
    return f"'{resolved}'"
