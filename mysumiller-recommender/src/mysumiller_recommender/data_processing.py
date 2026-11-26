import json
from pathlib import Path

import pandas as pd
from wine_pipeline.cleaning import clean_wines
from wine_pipeline.config import RATING_COLUMNS, WINE_COLUMNS
from wine_pipeline.features import add_catalog_features
from wine_pipeline.io import read_wines
from wine_pipeline.validation import validate_schema

from ._duckdb import connect_duckdb
from .config import (
    PROCESSED_DIR,
    RATINGS_FILE_NAME,
    WINE_FILE_NAME,
    resolve_source_file,
    sql_path,
)

LIST_COLUMNS = ("Grapes", "Harmonize", "Vintages")
USER_SAMPLE_DIVISOR = 211
USER_SAMPLE_VERSION = "duckdb-hash-user-mod-211-v1"


def create_user_history_sample(
    source_path: Path,
    output_path: Path,
    divisor: int = USER_SAMPLE_DIVISOR,
    memory_limit: str = "768MB",
) -> int:
    if divisor < 1:
        raise ValueError("divisor must be positive")
    _validate_rating_header(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f"{output_path.stem}.tmp.csv")
    connection = connect_duckdb(memory_limit=memory_limit)
    try:
        result = connection.execute(
            f"""
            COPY (
                SELECT RatingID, UserID, WineID, Vintage, Rating, Date
                FROM read_csv_auto(
                    {sql_path(source_path)}, header=true, encoding='utf-8',
                    sample_size=100000, types={{'Vintage': 'VARCHAR'}}
                )
                WHERE hash(UserID) % {int(divisor)} = 0
            )
            TO {sql_path(temporary_output)} (FORMAT CSV, HEADER true)
            """
        ).fetchone()
        if not result[0]:
            raise ValueError("User-history sample is empty")
        temporary_output.replace(output_path)
        return int(result[0])
    finally:
        connection.close()


def _token_string(value: object) -> str | None:
    if not isinstance(value, list):
        return None
    return "|".join(str(token).strip() for token in value if str(token).strip())


def prepare_catalog(
    source_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[Path, dict[str, object]]:
    source = source_path or resolve_source_file(WINE_FILE_NAME)
    destination = output_path or PROCESSED_DIR / "catalog.parquet"
    original = read_wines(source)
    schema = validate_schema(original, "wines")
    if not schema["valid"]:
        raise ValueError(f"Wine catalog schema is invalid: {schema['missing_columns']}")
    if original["WineID"].isna().any() or original["WineID"].duplicated().any():
        raise ValueError("WineID must be present and unique in the wine catalog")

    cleaned, parse_errors = clean_wines(original)
    catalog = add_catalog_features(cleaned)
    for column in LIST_COLUMNS:
        if column in catalog:
            catalog[f"{column}Tokens"] = catalog[column].map(_token_string)
            catalog[column] = catalog[column].map(
                lambda value: json.dumps(value, ensure_ascii=False)
                if isinstance(value, list)
                else None
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(destination, index=False, compression="zstd")
    return destination, {
        "rows": int(len(catalog)),
        "source_columns": list(WINE_COLUMNS),
        "processed_columns": list(catalog.columns),
        "list_parse_errors": int(len(parse_errors)),
        "output_path": str(destination),
    }


def _validate_rating_header(source_path: Path) -> None:
    header = pd.read_csv(source_path, nrows=0, encoding="utf-8-sig")
    schema = validate_schema(header, "ratings")
    if not schema["valid"]:
        raise ValueError(f"Ratings schema is invalid: {schema['missing_columns']}")
    if tuple(header.columns) != tuple(RATING_COLUMNS):
        raise ValueError("Ratings columns differ from the expected X-Wines schema")


def build_enriched_interactions(
    ratings_path: Path | None = None,
    catalog_path: Path | None = None,
    output_path: Path | None = None,
    memory_limit: str = "768MB",
) -> tuple[Path, dict[str, object]]:
    ratings_source = ratings_path or resolve_source_file(RATINGS_FILE_NAME)
    catalog_source = catalog_path or PROCESSED_DIR / "catalog.parquet"
    destination = output_path or PROCESSED_DIR / "interactions_enriched.parquet"
    if not catalog_source.is_file():
        raise FileNotFoundError(
            f"Processed catalog not found: {catalog_source}. Run prepare_catalog first."
        )
    _validate_rating_header(ratings_source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = destination.with_name(f"{destination.stem}.tmp.parquet")
    if temporary_output.exists():
        temporary_output.unlink()

    connection = connect_duckdb(memory_limit=memory_limit)
    try:
        catalog_relation = f"read_parquet({sql_path(catalog_source)})"
        ratings_relation = (
            f"read_csv_auto({sql_path(ratings_source)}, header=true, "
            "encoding='utf-8', sample_size=100000, types={'Vintage': 'VARCHAR'})"
        )
        duplicate_wines = connection.execute(
            f"SELECT COUNT(*) FROM ("
            f"SELECT WineID FROM {catalog_relation} "
            "GROUP BY WineID HAVING COUNT(*) > 1)"
        ).fetchone()[0]
        if duplicate_wines:
            raise ValueError(f"Catalog contains {duplicate_wines} duplicate WineID values")

        audit = connection.execute(
            f"""
            SELECT
                COUNT(*) AS rating_count,
                COUNT(*) FILTER (WHERE TRY_CAST(r.Date AS TIMESTAMP) IS NULL) AS invalid_dates,
                COUNT(*) FILTER (WHERE c.WineID IS NULL) AS unmatched_wines,
                COUNT(DISTINCT r.RatingID) AS unique_rating_ids,
                COUNT(*) FILTER (
                    WHERE TRY_CAST(r.RatingID AS BIGINT) IS NULL
                       OR TRY_CAST(r.UserID AS BIGINT) IS NULL
                       OR TRY_CAST(r.WineID AS BIGINT) IS NULL
                       OR TRY_CAST(r.Rating AS DOUBLE) IS NULL
                       OR TRY_CAST(r.Rating AS DOUBLE) < 1
                       OR TRY_CAST(r.Rating AS DOUBLE) > 5
                ) AS invalid_records
            FROM {ratings_relation} AS r
            LEFT JOIN {catalog_relation} AS c USING (WineID)
            """
        ).fetchone()
        if audit[1]:
            raise ValueError(f"Ratings contain {audit[1]} missing or invalid Date values")
        if audit[2]:
            raise ValueError(f"Ratings contain {audit[2]} WineID values missing from the catalog")
        if audit[0] != audit[3]:
            raise ValueError(
                f"RatingID is not unique: {audit[0] - audit[3]} duplicate IDs detected"
            )
        if audit[4]:
            raise ValueError(f"Ratings contain {audit[4]} invalid identifiers or values")

        connection.execute(
            f"""
            COPY (
                SELECT
                    CAST(r.RatingID AS BIGINT) AS RatingID,
                    CAST(r.UserID AS BIGINT) AS UserID,
                    CAST(r.WineID AS BIGINT) AS WineID,
                    TRY_CAST(r.Vintage AS INTEGER) AS Vintage,
                    TRY_CAST(r.Rating AS DOUBLE) AS Rating,
                    TRY_CAST(r.Date AS TIMESTAMP) AS Date,
                    c.* EXCLUDE (WineID),
                    'X-Wines' AS source
                FROM {ratings_relation} AS r
                INNER JOIN {catalog_relation} AS c USING (WineID)
            )
            TO {sql_path(temporary_output)}
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
            """
        )
        temporary_output.replace(destination)
        return destination, {
            "rows": int(audit[0]),
            "unmatched_wine_ids": int(audit[2]),
            "invalid_dates": int(audit[1]),
            "duplicate_rating_ids": int(audit[0] - audit[3]),
            "output_path": str(destination),
        }
    finally:
        connection.close()


def process_sources(
    memory_limit: str = "768MB",
) -> dict[str, object]:
    wine_source = resolve_source_file(WINE_FILE_NAME)
    ratings_source = resolve_source_file(RATINGS_FILE_NAME)
    catalog_path, catalog_stats = prepare_catalog(wine_source)
    ratings_sample = PROCESSED_DIR.parent / "interim" / "ratings_user_sample.csv"
    sample_rows = create_user_history_sample(
        ratings_source, ratings_sample, memory_limit=memory_limit
    )
    interactions_path, interaction_stats = build_enriched_interactions(
        ratings_path=ratings_sample,
        catalog_path=catalog_path,
        memory_limit=memory_limit,
    )
    manifest = {
        "wine_source": _source_identity(wine_source),
        "ratings_source": _source_identity(ratings_source),
        "ratings_sample_method": USER_SAMPLE_VERSION,
        "ratings_sample_rows": sample_rows,
        "catalog_output": str(catalog_path),
        "interactions_output": str(interactions_path),
    }
    manifest_path = PROCESSED_DIR / "source_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "catalog": catalog_stats,
        "interactions": interaction_stats,
        "ratings_sample": {
            "rows": sample_rows,
            "method": USER_SAMPLE_VERSION,
            "path": str(ratings_sample),
        },
        "processed_interactions_path": str(interactions_path),
        "source_manifest": manifest,
    }


def _source_identity(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def processed_sources_are_current() -> bool:
    manifest_path = PROCESSED_DIR / "source_manifest.json"
    catalog_path = PROCESSED_DIR / "catalog.parquet"
    interactions_path = PROCESSED_DIR / "interactions_enriched.parquet"
    if not manifest_path.is_file() or not catalog_path.is_file() or not interactions_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        manifest.get("wine_source") == _source_identity(resolve_source_file(WINE_FILE_NAME))
        and manifest.get("ratings_source")
        == _source_identity(resolve_source_file(RATINGS_FILE_NAME))
        and manifest.get("ratings_sample_method") == USER_SAMPLE_VERSION
    )


def read_eda_sample(
    source_path: Path,
    sample_size: int = 100_000,
    seed: int = 42,
    memory_limit: str = "768MB",
) -> pd.DataFrame:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if not source_path.is_file():
        raise FileNotFoundError(f"Enriched data not found: {source_path}")
    connection = connect_duckdb(memory_limit=memory_limit)
    try:
        seed_value = ((seed % (2**32)) / (2**32)) * 2.0 - 1.0
        connection.execute("SELECT setseed(?)", [seed_value])
        return connection.execute(
            f"""
            SELECT * FROM read_parquet({sql_path(source_path)})
            USING SAMPLE reservoir({int(sample_size)} ROWS)
            """
        ).fetchdf()
    finally:
        connection.close()
