import json
import math
from pathlib import Path

import pandas as pd

from ._duckdb import connect_duckdb
from .config import sql_path

SPLIT_WINDOWS = {
    "train": ("2012-01-01", "2020-01-01"),
    "validation": ("2020-01-01", "2021-01-01"),
    "test": ("2021-01-01", "2022-01-01"),
}


def _atomic_copy(
    connection,
    query: str,
    output_path: Path,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f"{output_path.stem}.tmp.parquet")
    if temporary_output.exists():
        temporary_output.unlink()
    copied = connection.execute(
        f"COPY ({query}) TO {sql_path(temporary_output)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
    ).fetchone()
    temporary_output.replace(output_path)
    return int(copied[0])


def create_temporal_splits(
    source_path: Path,
    output_root: Path,
    memory_limit: str = "768MB",
) -> dict[str, int]:
    if not source_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {source_path}")
    output_root.mkdir(parents=True, exist_ok=True)
    connection = connect_duckdb(memory_limit=memory_limit)
    try:
        source = f"read_parquet({sql_path(source_path)})"
        outside_count = connection.execute(
            f"""
            SELECT COUNT(*) FROM {source}
            WHERE Date IS NULL
               OR CAST(Date AS DATE) < DATE '2012-01-01'
               OR CAST(Date AS DATE) >= DATE '2022-01-01'
            """
        ).fetchone()[0]
        if outside_count:
            raise ValueError(
                f"{outside_count} records have missing dates or dates outside "
                "the supported 2012-2021 split range"
            )

        counts = {}
        for split_name, (start_date, end_date) in SPLIT_WINDOWS.items():
            output_path = output_root / split_name / "part-000.parquet"
            counts[split_name] = _atomic_copy(
                connection,
                f"""
                SELECT * FROM {source}
                WHERE CAST(Date AS DATE) >= DATE '{start_date}'
                  AND CAST(Date AS DATE) < DATE '{end_date}'
                """,
                output_path,
            )
            if counts[split_name] == 0:
                raise ValueError(f"Temporal split '{split_name}' contains no records")

        manifest = {
            "source": str(source_path),
            "windows": {
                name: {"start_inclusive": start, "end_exclusive": end}
                for name, (start, end) in SPLIT_WINDOWS.items()
            },
            "counts": counts,
            "date_tie_policy": "All ratings on a calendar day use only earlier calendar days as history.",
        }
        (output_root / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return counts
    finally:
        connection.close()


def create_stratified_sample(
    source_path: Path,
    output_path: Path,
    max_rows: int,
    seed: int = 42,
    memory_limit: str = "768MB",
) -> dict[str, object]:
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    if not source_path.is_file():
        raise FileNotFoundError(f"Split dataset not found: {source_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection = connect_duckdb(memory_limit=memory_limit)
    try:
        source = f"read_parquet({sql_path(source_path)})"
        base = f"""
            SELECT *,
                YEAR(CAST(Date AS DATE)) AS event_year,
                CASE
                    WHEN COALESCE(UserHistoryCount, 0) = 0 THEN '0'
                    WHEN UserHistoryCount < 5 THEN '1-4'
                    WHEN UserHistoryCount < 20 THEN '5-19'
                    ELSE '20+'
                END AS history_cohort
            FROM {source}
        """
        strata = connection.execute(
            f"""
            SELECT event_year, history_cohort, COUNT(*) AS row_count
            FROM ({base})
            GROUP BY event_year, history_cohort
            """
        ).fetchdf()
        total_rows = int(strata["row_count"].sum())
        sample_size = min(max_rows, total_rows)
        if sample_size == total_rows:
            copied = _atomic_copy(
                connection,
                f"SELECT * EXCLUDE (event_year, history_cohort) FROM ({base}) "
                "ORDER BY Date, RatingID",
                output_path,
            )
            return {"rows": copied, "requested_rows": max_rows, "seed": seed}

        exact_quotas = strata["row_count"].map(
            lambda count: sample_size * int(count) / total_rows
        )
        quotas = exact_quotas.map(math.floor).astype(int)
        remainder = sample_size - int(quotas.sum())
        remainders = (exact_quotas - quotas).sort_values(ascending=False, kind="stable")
        for index in remainders.index[:remainder]:
            quotas.loc[index] += 1
        allocation = strata[["event_year", "history_cohort"]].copy()
        allocation["quota"] = quotas
        allocation = allocation[allocation["quota"] > 0]
        connection.register("sample_quotas", allocation)

        sample_query = f"""
            WITH ranked AS (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_year, history_cohort
                        ORDER BY MD5(CAST(RatingID AS VARCHAR) || '|{seed}')
                    ) AS sample_rank
                FROM ({base})
            )
            SELECT ranked.* EXCLUDE (event_year, history_cohort, sample_rank)
            FROM ranked
            INNER JOIN sample_quotas
                USING (event_year, history_cohort)
            WHERE sample_rank <= quota
            ORDER BY Date, RatingID
        """
        copied = _atomic_copy(connection, sample_query, output_path)
        return {
            "rows": copied,
            "requested_rows": max_rows,
            "seed": seed,
            "strata": int(len(allocation)),
        }
    finally:
        connection.close()
