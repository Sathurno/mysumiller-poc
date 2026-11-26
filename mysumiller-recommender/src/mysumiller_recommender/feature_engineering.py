from pathlib import Path

from ._duckdb import connect_duckdb
from .config import sql_path

PROFILE_ATTRIBUTES = {
    "Acidity": "UserAcidityMean",
    "Body": "UserBodyMean",
    "Type": "UserTypeMean",
    "Country": "UserCountryMean",
}


def _prior_window(partition_by: str) -> str:
    partition = f"PARTITION BY {partition_by} " if partition_by else ""
    return (
        f"({partition}ORDER BY CAST(Date AS DATE) "
        "RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1' DAY PRECEDING)"
    )


def add_point_in_time_features(
    source_path: Path,
    output_path: Path,
    memory_limit: str = "768MB",
) -> dict[str, object]:
    if not source_path.is_file():
        raise FileNotFoundError(f"Enriched data not found: {source_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f"{output_path.stem}.tmp.parquet")
    connection = connect_duckdb(memory_limit=memory_limit)
    try:
        source = f"read_parquet({sql_path(source_path)})"
        columns = {
            row[0]
            for row in connection.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        }
        required = {"RatingID", "UserID", "WineID", "Rating", "Date"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(f"Input is missing required columns: {missing}")

        profile_expressions = []
        for attribute, output_name in PROFILE_ATTRIBUTES.items():
            if attribute in columns:
                window = _prior_window(f"UserID, {attribute}")
                profile_expressions.append(
                    f"CASE WHEN {attribute} IS NOT NULL THEN "
                    f"AVG(Rating) OVER {window} END AS {output_name}"
                )
        select_expressions = [
            f"COUNT(*) OVER {_prior_window('UserID')} AS UserHistoryCount",
            f"AVG(Rating) OVER {_prior_window('UserID')} AS UserHistoryMean",
            f"STDDEV_SAMP(Rating) OVER {_prior_window('UserID')} AS UserHistoryStd",
            f"COUNT(*) OVER {_prior_window('WineID')} AS WinePriorCount",
            f"AVG(Rating) OVER {_prior_window('WineID')} AS WinePriorMean",
            *profile_expressions,
        ]
        connection.execute(
            f"""
            COPY (
                SELECT *, {", ".join(select_expressions)}
                FROM {source}
            )
            TO {sql_path(temporary_output)}
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
            """
        )
        row_count = connection.execute(
            f"SELECT COUNT(*) FROM read_parquet({sql_path(temporary_output)})"
        ).fetchone()[0]
        temporary_output.replace(output_path)
        return {
            "rows": int(row_count),
            "profile_features": [
                "UserHistoryCount",
                "UserHistoryMean",
                "UserHistoryStd",
                "WinePriorCount",
                "WinePriorMean",
                *[
                    name
                    for attribute, name in PROFILE_ATTRIBUTES.items()
                    if attribute in columns
                ],
            ],
            "same_day_history_excluded": True,
            "output_path": str(output_path),
        }
    finally:
        connection.close()
