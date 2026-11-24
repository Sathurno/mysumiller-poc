"""Full, streaming feasibility profile for X-Wines ratings and wine catalog."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
RATINGS_PATH = PROJECT_DIR / "data" / "raw" / "XWines_Full_21M_ratings.csv"
WINES_PATH = PROJECT_DIR / "data" / "raw" / "XWines_Full_100K_wines.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
CHUNK_SIZE = 500_000
RATING_COLUMNS = ["RatingID", "UserID", "WineID", "Vintage", "Rating", "Date"]
USER_THRESHOLDS = [2, 5, 10, 20, 30, 50, 100]


def _read_rating_chunks(columns: list[str] | None = None):
    return pd.read_csv(
        RATINGS_PATH,
        usecols=columns,
        dtype="string",
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8",
    )


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _distribution(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "minimum": None,
            "maximum": None,
        }
    quantiles = np.percentile(values, [50, 75, 90, 95, 99])
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(quantiles[0]),
        "p75": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "minimum": int(np.min(values)),
        "maximum": int(np.max(values)),
    }


def _count_rows_by_year_month(
    year_counts: Counter[int], month_counts: Counter[str], dates: pd.Series
) -> None:
    valid_dates = dates.dropna()
    if valid_dates.empty:
        return
    year_counts.update(valid_dates.dt.year.value_counts().to_dict())
    month_counts.update(valid_dates.dt.strftime("%Y-%m").value_counts().to_dict())


def _load_catalog() -> tuple[pd.DataFrame, set[int]]:
    wines = pd.read_csv(WINES_PATH, low_memory=False, encoding="utf-8")
    wine_ids = pd.to_numeric(wines["WineID"], errors="coerce").dropna().astype("int64")
    return wines, set(wine_ids.tolist())


def analyze() -> dict[str, Any]:
    if not RATINGS_PATH.is_file() or not WINES_PATH.is_file():
        raise FileNotFoundError("Expected both original X-Wines CSV files under data/raw.")

    wines, catalog_wine_ids = _load_catalog()
    rating_rows = 0
    null_counts = Counter()
    invalid_numeric_counts = Counter()
    invalid_rating_count = 0
    invalid_rating_step_count = 0
    invalid_date_count = 0
    matched_rating_rows = 0
    unmatched_rating_rows = 0
    unique_rating_values = Counter()
    year_counts: Counter[int] = Counter()
    month_counts: Counter[str] = Counter()
    user_count_chunks: list[pd.Series] = []
    wine_count_chunks: list[pd.Series] = []
    rating_id_chunks: list[np.ndarray] = []
    pair_key_chunks: list[np.ndarray] = []
    user_wine_vintage_chunks: list[np.ndarray] = []
    wine_ids_seen: set[int] = set()
    vintage_codes: dict[str, int] = {}
    unmatched_wine_ids: set[int] = set()
    earliest_rating_date: pd.Timestamp | None = None
    latest_rating_date: pd.Timestamp | None = None

    for chunk_number, chunk in enumerate(_read_rating_chunks(), start=1):
        rating_rows += len(chunk)
        for column in RATING_COLUMNS:
            null_counts[column] += int(chunk[column].isna().sum())

        rating_id = _numeric(chunk["RatingID"])
        user_id = _numeric(chunk["UserID"])
        wine_id = _numeric(chunk["WineID"])
        rating = _numeric(chunk["Rating"])

        invalid_numeric_counts["RatingID"] += int(
            (chunk["RatingID"].notna() & rating_id.isna()).sum()
        )
        invalid_numeric_counts["UserID"] += int(
            (chunk["UserID"].notna() & user_id.isna()).sum()
        )
        invalid_numeric_counts["WineID"] += int(
            (chunk["WineID"].notna() & wine_id.isna()).sum()
        )
        invalid_numeric_counts["Rating"] += int(
            (chunk["Rating"].notna() & rating.isna()).sum()
        )

        valid_rating = rating.dropna()
        invalid_rating_count += int(((valid_rating < 1) | (valid_rating > 5)).sum())
        in_range = valid_rating[(valid_rating >= 1) & (valid_rating <= 5)]
        invalid_rating_step_count += int(
            (~np.isclose((in_range.to_numpy(dtype="float64") * 2) % 1, 0)).sum()
        )
        unique_rating_values.update(
            {str(float(value)): int(count) for value, count in valid_rating.value_counts().items()}
        )

        parsed_date = pd.to_datetime(
            chunk["Date"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
        )
        invalid_date_count += int((chunk["Date"].notna() & parsed_date.isna()).sum())
        _count_rows_by_year_month(year_counts, month_counts, parsed_date)
        valid_dates = parsed_date.dropna()
        if not valid_dates.empty:
            chunk_earliest = valid_dates.min()
            chunk_latest = valid_dates.max()
            earliest_rating_date = (
                chunk_earliest
                if earliest_rating_date is None
                else min(earliest_rating_date, chunk_earliest)
            )
            latest_rating_date = (
                chunk_latest
                if latest_rating_date is None
                else max(latest_rating_date, chunk_latest)
            )

        valid_user = user_id.notna()
        valid_wine = wine_id.notna()
        valid_pair = valid_user & valid_wine
        valid_wine_ids = wine_id[valid_wine].astype("int64")
        if len(valid_wine_ids):
            wine_count_chunks.append(pd.Series(valid_wine_ids.to_numpy()).value_counts(sort=False))
            wine_ids_seen.update(np.unique(valid_wine_ids.to_numpy()).tolist())
        if valid_pair.any():
            users = user_id[valid_pair].astype("int64").to_numpy()
            wines_for_pair = wine_id[valid_pair].astype("int64").to_numpy()
            if users.max() >= 2**24 or wines_for_pair.max() >= 2**32:
                raise ValueError("ID values exceed the supported packed-key range.")

            user_count_chunks.append(
                pd.Series(users).value_counts(sort=False)
            )
            wine_ids_seen.update(np.unique(wines_for_pair).tolist())

            pair_keys = (users.astype("uint64") << np.uint64(32)) | wines_for_pair.astype(
                "uint64"
            )
            pair_key_chunks.append(pair_keys)

            vintage_values = chunk.loc[valid_pair, "Vintage"].fillna("<MISSING>").astype(str)
            new_vintages = pd.unique(vintage_values)
            for value in new_vintages:
                if value not in vintage_codes:
                    vintage_codes[value] = len(vintage_codes)
            if len(vintage_codes) >= 256:
                raise ValueError("Unexpectedly high number of distinct Vintage values.")
            vintage_codes_for_rows = vintage_values.map(vintage_codes).to_numpy(dtype="uint64")
            triplet_keys = (
                (users.astype("uint64") << np.uint64(40))
                | (wines_for_pair.astype("uint64") << np.uint64(8))
                | vintage_codes_for_rows
            )
            user_wine_vintage_chunks.append(triplet_keys)

        valid_rating_id = rating_id.dropna().astype("int64").to_numpy()
        rating_id_chunks.append(valid_rating_id)

        if len(valid_wine_ids):
            unique_chunk_wine_ids = np.unique(valid_wine_ids.to_numpy())
            unknown_ids = [
                int(value)
                for value in unique_chunk_wine_ids
                if int(value) not in catalog_wine_ids
            ]
            unmatched_wine_ids.update(unknown_ids)
            matched_mask = valid_wine_ids.isin(catalog_wine_ids)
            matched_rating_rows += int(matched_mask.sum())
            unmatched_rating_rows += int((~matched_mask).sum())

        if chunk_number % 5 == 0:
            print(f"Leídas {rating_rows:,} valoraciones...", flush=True)

    user_rating_counts = (
        pd.concat(user_count_chunks).groupby(level=0).sum().sort_index()
        if user_count_chunks
        else pd.Series(dtype="int64")
    )
    per_user_ratings = user_rating_counts.to_numpy(dtype="int64")
    wine_rating_counts = (
        pd.concat(wine_count_chunks).groupby(level=0).sum().sort_index()
        if wine_count_chunks
        else pd.Series(dtype="int64")
    )
    per_wine_ratings = wine_rating_counts.to_numpy(dtype="int64")

    all_rating_ids = np.concatenate(rating_id_chunks) if rating_id_chunks else np.array([], dtype="int64")
    unique_rating_ids, rating_id_frequencies = np.unique(all_rating_ids, return_counts=True)
    duplicate_rating_ids = int(np.sum(rating_id_frequencies - 1))
    duplicate_rating_id_values = unique_rating_ids[rating_id_frequencies > 1]

    all_pair_keys = np.concatenate(pair_key_chunks) if pair_key_chunks else np.array([], dtype="uint64")
    unique_pair_keys, pair_frequencies = np.unique(all_pair_keys, return_counts=True)
    unique_user_wine_pairs = int(len(unique_pair_keys))
    repeated_user_wine_rows = int(np.sum(pair_frequencies - 1))
    repeated_user_wine_pairs = int(np.sum(pair_frequencies > 1))
    user_unique_wine_counts = np.unique(
        (unique_pair_keys >> np.uint64(32)).astype("uint32"), return_counts=True
    )[1]
    unique_pair_wine_ids = (
        unique_pair_keys & np.uint64(0xFFFFFFFF)
    ).astype("uint32")
    distinct_users_per_wine = np.unique(unique_pair_wine_ids, return_counts=True)[1]
    co_rater_pair_events = sum(
        int(count) * (int(count) - 1) // 2 for count in distinct_users_per_wine
    )

    all_triplet_keys = (
        np.concatenate(user_wine_vintage_chunks)
        if user_wine_vintage_chunks
        else np.array([], dtype="uint64")
    )
    unique_triplets, triplet_frequencies = np.unique(all_triplet_keys, return_counts=True)
    repeated_user_wine_vintage_rows = int(np.sum(triplet_frequencies - 1))
    repeated_user_wine_vintage_keys = int(np.sum(triplet_frequencies > 1))

    exact_duplicate_rows = 0
    if len(duplicate_rating_id_values):
        duplicate_id_set = set(duplicate_rating_id_values.tolist())
        duplicate_id_rows = []
        for chunk in _read_rating_chunks():
            ids = _numeric(chunk["RatingID"])
            candidates = chunk.loc[ids.isin(duplicate_id_set)]
            if not candidates.empty:
                duplicate_id_rows.append(candidates)
        if duplicate_id_rows:
            duplicate_candidates = pd.concat(duplicate_id_rows, ignore_index=True)
            exact_duplicate_rows = int(duplicate_candidates.duplicated(keep="first").sum())

    catalog_duplicate_rows = int(wines.duplicated().sum())
    catalog_duplicate_wine_ids = int(wines["WineID"].duplicated(keep=False).sum())
    catalog_nulls = {
        str(column): int(count)
        for column, count in wines.isna().sum().items()
        if count
    }

    threshold_counts = {
        str(threshold): int(np.sum(per_user_ratings >= threshold))
        for threshold in USER_THRESHOLDS
    }
    total_users = int(len(per_user_ratings))
    thresholds = {
        threshold: {
            "users": count,
            "percent_users": (100.0 * count / total_users) if total_users else None,
        }
        for threshold, count in (
            (int(key), value) for key, value in threshold_counts.items()
        )
    }
    distinct_wine_thresholds = {
        str(threshold): {
            "users": int(np.sum(user_unique_wine_counts >= threshold)),
            "percent_users": (
                100.0 * float(np.sum(user_unique_wine_counts >= threshold)) / total_users
                if total_users
                else None
            ),
        }
        for threshold in USER_THRESHOLDS
    }
    year_distribution = {str(year): int(count) for year, count in sorted(year_counts.items())}
    month_distribution = {month: int(count) for month, count in sorted(month_counts.items())}

    date_range = {
        "first_rating_year": min(year_counts) if year_counts else None,
        "last_rating_year": max(year_counts) if year_counts else None,
        "first_rating_datetime": (
            earliest_rating_date.strftime("%Y-%m-%d %H:%M:%S")
            if earliest_rating_date is not None
            else None
        ),
        "last_rating_datetime": (
            latest_rating_date.strftime("%Y-%m-%d %H:%M:%S")
            if latest_rating_date is not None
            else None
        ),
        "valid_date_rows": int(sum(year_counts.values())),
        "missing_date_rows": int(null_counts["Date"]),
        "invalid_nonempty_date_rows": int(invalid_date_count),
    }

    metrics: dict[str, Any] = {
        "scope": {
            "dataset": "X-Wines",
            "ratings_scope": "complete_local_csv",
            "catalog_scope": "complete_local_csv",
            "ratings_source": str(RATINGS_PATH.relative_to(PROJECT_DIR)),
            "catalog_source": str(WINES_PATH.relative_to(PROJECT_DIR)),
            "ratings_file_bytes": RATINGS_PATH.stat().st_size,
            "catalog_file_bytes": WINES_PATH.stat().st_size,
            "chunk_size_rows": CHUNK_SIZE,
            "source_files_modified": False,
        },
        "ratings": {
            "rows": int(rating_rows),
            "users": total_users,
            "distinct_wines": int(len(wine_ids_seen)),
            "unique_user_wine_pairs": unique_user_wine_pairs,
            "user_wine_matrix_density_percent": (
                100.0 * unique_user_wine_pairs / (total_users * len(wine_ids_seen))
                if total_users and wine_ids_seen
                else None
            ),
            "distinct_users_per_wine": _distribution(distinct_users_per_wine.astype("int64")),
            "wines_with_at_least_n_distinct_users": {
                str(threshold): int(np.sum(distinct_users_per_wine >= threshold))
                for threshold in [2, 5, 10, 20, 50, 100]
            },
            "co_rater_pair_events_summed_over_wines": co_rater_pair_events,
            "ratings_per_wine": _distribution(per_wine_ratings),
            "wines_with_at_least_n_ratings": {
                str(threshold): int(np.sum(per_wine_ratings >= threshold))
                for threshold in [2, 5, 10, 20, 50, 100]
            },
            "distinct_rating_ids": int(len(unique_rating_ids)),
            "nulls_by_column": {key: int(null_counts[key]) for key in RATING_COLUMNS},
            "invalid_numeric_values_by_column": dict(invalid_numeric_counts),
            "invalid_ratings_out_of_range_1_to_5": int(invalid_rating_count),
            "in_range_ratings_off_half_star_steps": int(invalid_rating_step_count),
            "rating_value_counts": dict(sorted(unique_rating_values.items(), key=lambda item: float(item[0]))),
            "exact_duplicate_rows": exact_duplicate_rows,
            "duplicate_rating_id_rows": duplicate_rating_ids,
            "duplicate_rating_id_values": int(len(duplicate_rating_id_values)),
            "repeated_user_wine_rows_beyond_first": repeated_user_wine_rows,
            "user_wine_pairs_appearing_more_than_once": repeated_user_wine_pairs,
            "unique_user_wine_pairs": unique_user_wine_pairs,
            "repeated_user_wine_vintage_rows_beyond_first": repeated_user_wine_vintage_rows,
            "user_wine_vintage_keys_appearing_more_than_once": repeated_user_wine_vintage_keys,
            "temporal_coverage": date_range,
            "ratings_by_year": year_distribution,
            "ratings_by_month": month_distribution,
            "wine_id_referential_integrity": {
                "matched_rating_rows": int(matched_rating_rows),
                "unmatched_rating_rows": int(unmatched_rating_rows),
                "match_rate_percent": (
                    100.0 * matched_rating_rows / (matched_rating_rows + unmatched_rating_rows)
                    if matched_rating_rows + unmatched_rating_rows
                    else None
                ),
                "unmatched_distinct_wine_ids": sorted(unmatched_wine_ids),
                "distinct_unmatched_wine_id_count": int(len(unmatched_wine_ids)),
            },
        },
        "users": {
            "ratings_per_user": _distribution(per_user_ratings),
            "users_with_at_least_n_ratings": thresholds,
            "distinct_wines_per_user": _distribution(user_unique_wine_counts.astype("int64")),
            "users_with_at_least_n_distinct_wines": distinct_wine_thresholds,
            "distinct_wines_per_user_mean": (
                float(np.mean(user_unique_wine_counts)) if len(user_unique_wine_counts) else None
            ),
        },
        "catalog": {
            "rows": int(len(wines)),
            "columns": int(len(wines.columns)),
            "distinct_wine_ids": int(wines["WineID"].nunique(dropna=True)),
            "null_counts": catalog_nulls,
            "exact_duplicate_rows": catalog_duplicate_rows,
            "duplicate_wine_id_rows": catalog_duplicate_wine_ids,
            "has_user_id_column": "UserID" in wines.columns,
        },
    }

    _write_json(metrics)
    _create_figures(
        metrics,
        per_user_ratings,
        user_unique_wine_counts,
        per_wine_ratings,
    )
    print(f"Análisis completo: {rating_rows:,} ratings, {total_users:,} usuarios.")
    return metrics


def _write_json(metrics: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _create_figures(
    metrics: dict[str, Any],
    user_ratings: np.ndarray,
    user_unique_wines: np.ndarray,
    per_wine_ratings: np.ndarray,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_dir = OUTPUT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bins = np.logspace(0, math.log10(max(2, int(user_ratings.max()))), 55)
    axis.hist(user_ratings, bins=bins, color="#4472C4", edgecolor="white")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        title="Historial completo de valoraciones por usuario",
        xlabel="Número de valoraciones por usuario (escala log)",
        ylabel="Número de usuarios (escala log)",
    )
    fig.savefig(figure_dir / "ratings_per_user_distribution.png", dpi=160)
    plt.close(fig)

    thresholds = metrics["users"]["users_with_at_least_n_ratings"]
    threshold_values = list(thresholds)
    threshold_labels = [str(value) for value in threshold_values]
    percentages = [thresholds[value]["percent_users"] for value in threshold_values]
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bars = axis.barh(threshold_labels, percentages, color="#70AD47")
    axis.bar_label(bars, fmt="%.1f%%", padding=3)
    axis.set(
        title="Usuarios con historial mínimo",
        xlabel="Usuarios que alcanzan el umbral (%)",
        ylabel="Umbral de valoraciones por usuario",
        xlim=(0, min(110, max(percentages, default=0) * 1.2 + 5)),
    )
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    fig.savefig(figure_dir / "users_by_rating_threshold.png", dpi=160)
    plt.close(fig)

    distinct_thresholds = metrics["users"]["users_with_at_least_n_distinct_wines"]
    distinct_labels = list(distinct_thresholds)
    distinct_percentages = [
        distinct_thresholds[key]["percent_users"] for key in distinct_labels
    ]
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    distinct_bars = axis.barh(distinct_labels, distinct_percentages, color="#ED7D31")
    axis.bar_label(distinct_bars, fmt="%.1f%%", padding=3)
    axis.set(
        title="Usuarios por número de vinos distintos valorados",
        xlabel="Usuarios que alcanzan el umbral (%)",
        ylabel="Umbral de vinos distintos",
        xlim=(0, min(110, max(distinct_percentages, default=0) * 1.2 + 5)),
    )
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    fig.savefig(figure_dir / "users_by_distinct_wine_threshold.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bins = np.logspace(0, math.log10(max(2, int(user_unique_wines.max()))), 50)
    axis.hist(user_unique_wines, bins=bins, color="#ED7D31", edgecolor="white")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        title="Vinos únicos valorados por usuario",
        xlabel="Número de vinos distintos por usuario (escala log)",
        ylabel="Número de usuarios (escala log)",
    )
    fig.savefig(figure_dir / "distinct_wines_per_user.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bins = np.logspace(0, math.log10(max(2, int(per_wine_ratings.max()))), 55)
    axis.hist(per_wine_ratings, bins=bins, color="#8064A2")
    axis.set_xscale("log")
    axis.set(
        title="Historial de valoraciones por vino",
        xlabel="Número de valoraciones por vino (escala log)",
        ylabel="Número de vinos",
    )
    axis.set_yscale("log")
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(figure_dir / "ratings_per_wine_distribution.png", dpi=160)
    plt.close(fig)

    years = metrics["ratings"]["ratings_by_year"]
    year_x = [int(year) for year in years]
    year_y = [years[str(year)] for year in year_x]
    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.plot(year_x, year_y, marker="o", color="#5B9BD5")
    axis.set(
        title="Valoraciones por año (CSV completo)",
        xlabel="Año de Date",
        ylabel="Número de valoraciones",
    )
    axis.grid(alpha=0.25)
    fig.savefig(figure_dir / "ratings_by_year.png", dpi=160)
    plt.close(fig)

    rating_counts = metrics["ratings"]["rating_value_counts"]
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    labels = list(rating_counts)
    counts = [rating_counts[label] for label in labels]
    axis.bar(labels, counts, color="#A5A5A5")
    axis.set(
        title="Distribución de puntuaciones",
        xlabel="Rating",
        ylabel="Número de valoraciones",
    )
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(figure_dir / "rating_value_distribution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    analyze()
