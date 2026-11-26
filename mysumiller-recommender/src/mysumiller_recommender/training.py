import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import (
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from .data_processing import process_sources, processed_sources_are_current
from .evaluation import (
    evaluate_predictions,
    extract_feature_importance,
    write_evaluation_reports,
    write_feature_importance,
)
from .feature_engineering import add_point_in_time_features
from .recommenders.collaborative_filtering import UserCollaborativeFilter
from .splitting import create_stratified_sample, create_temporal_splits

NUMERIC_FEATURES = [
    "ABV",
    "GrapeCount",
    "VintageCount",
    "HasNonVintage",
    "Vintage",
    "UserHistoryCount",
    "UserHistoryMean",
    "UserHistoryStd",
    "WinePriorCount",
    "WinePriorMean",
    "UserAcidityMean",
    "UserBodyMean",
    "UserTypeMean",
    "UserCountryMean",
]
CATEGORICAL_FEATURES = [
    "Type",
    "Elaborate",
    "Body",
    "Acidity",
    "Code",
    "Country",
    "RegionID",
    "RegionName",
    "WineryID",
    "WineryName",
    "Website",
    "WineName",
]
TOKEN_FEATURES = ["GrapesTokens", "HarmonizeTokens", "VintagesTokens"]
EXCLUDED_PREDICTORS = {"RatingID", "UserID", "WineID", "Rating", "Date", "source"}
MODEL_NAMES = (
    "Ridge",
    "DecisionTree",
    "RandomForest",
    "ExtraTrees",
    "HistGradientBoosting",
)


def _dense_array(values):
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def _flatten_token_column(values):
    return pd.Series(np.asarray(values, dtype=object).reshape(-1)).fillna("").astype(str).tolist()


def _split_tokens(value: str) -> list[str]:
    return [token.strip() for token in value.split("|") if token.strip()]


def _model_features(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES + TOKEN_FEATURES
        if column in frame.columns and column not in EXCLUDED_PREDICTORS
    ]
    if not columns:
        raise ValueError("No supported model features are present in the dataset")
    features = frame.loc[:, columns].copy()
    numeric = [column for column in NUMERIC_FEATURES if column in columns]
    categorical = [
        column
        for column in CATEGORICAL_FEATURES + TOKEN_FEATURES
        if column in columns
    ]
    for column in numeric:
        features[column] = pd.to_numeric(
            features[column], errors="coerce"
        ).astype("float64")
    for column in categorical:
        features[column] = features[column].astype("string").astype("object")
        features.loc[features[column].isna(), column] = np.nan
    return features


def _make_preprocessor(
    dense: bool = False,
    scale_numeric: bool = False,
    feature_columns: list[str] | None = None,
):
    available_columns = set(feature_columns) if feature_columns is not None else None
    numeric_features = [
        column
        for column in NUMERIC_FEATURES
        if available_columns is None or column in available_columns
    ]
    categorical_features = [
        column
        for column in CATEGORICAL_FEATURES
        if available_columns is None or column in available_columns
    ]
    token_features = [
        column
        for column in TOKEN_FEATURES
        if available_columns is None or column in available_columns
    ]
    numeric_pipeline = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        numeric_pipeline.append(("scaler", StandardScaler()))
    categorical_pipeline = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=20,
                max_categories=16 if dense else 64,
                sparse_output=True,
                dtype=np.float32,
            ),
        ),
    ]
    token_pipeline = Pipeline(
        [
            (
                "flatten",
                FunctionTransformer(
                    _flatten_token_column,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "vectorizer",
                CountVectorizer(
                    tokenizer=_split_tokens,
                    token_pattern=None,
                    lowercase=False,
                    binary=True,
                    min_df=1,
                    max_features=128,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_pipeline), numeric_features),
            (
                "categorical",
                Pipeline(categorical_pipeline),
                categorical_features,
            ),
            *[
                (f"tokens_{column}", token_pipeline, [column])
                for column in token_features
            ],
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def _pipeline(
    model,
    dense: bool = False,
    scale_numeric: bool = False,
    feature_columns: list[str] | None = None,
) -> Pipeline:
    steps = [
        (
            "preprocess",
            _make_preprocessor(
                dense=dense,
                scale_numeric=scale_numeric,
                feature_columns=feature_columns,
            ),
        )
    ]
    if dense:
        steps.append(
            (
                "dense",
                FunctionTransformer(
                    _dense_array,
                    accept_sparse=True,
                    feature_names_out="one-to-one",
                ),
            )
        )
    steps.append(("model", model))
    return Pipeline(steps)


def create_model_pipelines(
    random_state: int = 42,
    feature_columns: list[str] | None = None,
) -> dict[str, tuple[Pipeline, dict[str, list]]]:
    return {
        "Ridge": (
            _pipeline(Ridge(), scale_numeric=True, feature_columns=feature_columns),
            {"model__alpha": [0.1, 1.0, 10.0]},
        ),
        "DecisionTree": (
            _pipeline(
                DecisionTreeRegressor(random_state=random_state),
                feature_columns=feature_columns,
            ),
            {
                "model__max_depth": [12, None],
                "model__min_samples_leaf": [10, 30],
            },
        ),
        "RandomForest": (
            _pipeline(
                RandomForestRegressor(
                    n_estimators=60,
                    random_state=random_state,
                    n_jobs=1,
                ),
                feature_columns=feature_columns,
            ),
            {
                "model__max_depth": [12, None],
                "model__min_samples_leaf": [10, 30],
            },
        ),
        "ExtraTrees": (
            _pipeline(
                ExtraTreesRegressor(
                    n_estimators=60,
                    random_state=random_state,
                    n_jobs=1,
                ),
                feature_columns=feature_columns,
            ),
            {
                "model__max_depth": [12, None],
                "model__min_samples_leaf": [10, 30],
            },
        ),
        "HistGradientBoosting": (
            _pipeline(
                HistGradientBoostingRegressor(
                    random_state=random_state,
                    early_stopping=True,
                ),
                dense=True,
                feature_columns=feature_columns,
            ),
            {
                "model__max_iter": [100, 200],
                "model__max_leaf_nodes": [15, 31],
            },
        ),
    }


def _time_ordered_cv(frame: pd.DataFrame, n_splits: int = 3):
    if "Date" not in frame:
        raise ValueError("Date is required for temporal cross-validation")
    event_days = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    if event_days.isna().any():
        raise ValueError("Date contains missing values in the training sample")
    unique_days = np.array(sorted(event_days.unique()))
    if len(unique_days) <= n_splits:
        raise ValueError(
            f"Need more than {n_splits} distinct dates for temporal cross-validation"
        )
    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds = []
    day_values = event_days.to_numpy()
    for train_day_indexes, validation_day_indexes in splitter.split(unique_days):
        train_days = unique_days[train_day_indexes]
        validation_days = unique_days[validation_day_indexes]
        train_indices = np.flatnonzero(np.isin(day_values, train_days))
        validation_indices = np.flatnonzero(np.isin(day_values, validation_days))
        if event_days.iloc[train_indices].max() >= event_days.iloc[validation_indices].min():
            raise RuntimeError("Temporal CV fold overlaps dates between train and validation")
        folds.append((train_indices, validation_indices))
    return folds


def prepare_modeling_data(
    memory_limit: str = "768MB",
) -> dict[str, object]:
    if processed_sources_are_current():
        enriched_path = PROCESSED_DIR / "interactions_enriched.parquet"
        processing = {
            "processed_interactions_path": str(enriched_path),
            "reused_processed_sources": True,
        }
    else:
        processing = process_sources(memory_limit=memory_limit)
        enriched_path = Path(processing["processed_interactions_path"])
    features_path = PROCESSED_DIR / "interactions_point_in_time.parquet"
    feature_stats = add_point_in_time_features(
        enriched_path,
        features_path,
        memory_limit=memory_limit,
    )
    counts = create_temporal_splits(
        features_path,
        PROCESSED_DIR.parent,
        memory_limit=memory_limit,
    )
    return {
        "sources": processing,
        "point_in_time_features": feature_stats,
        "splits": counts,
    }


def _read_parquet_frame(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required modeling dataset not found: {path}")
    return pd.read_parquet(path)


def _sample_frame(
    source_path: Path,
    sample_path: Path,
    max_rows: int,
    seed: int,
    memory_limit: str,
) -> pd.DataFrame:
    create_stratified_sample(
        source_path,
        sample_path,
        max_rows=max_rows,
        seed=seed,
        memory_limit=memory_limit,
    )
    return _read_parquet_frame(sample_path)


def estimate_safe_training_rows(
    train_path: Path,
    pilot_rows: int = 1_000,
    memory_budget_mb: int = 384,
    safety_factor: float = 3.0,
    maximum_rows: int = 50_000,
    seed: int = 42,
    memory_limit: str = "768MB",
) -> dict[str, object]:
    if memory_budget_mb < 32 or safety_factor <= 0 or maximum_rows < 1:
        raise ValueError("Memory budget, safety factor and maximum_rows must be positive")
    pilot_path = train_path.parent / "pilot_sample.parquet"
    pilot = _sample_frame(
        train_path, pilot_path, pilot_rows, seed, memory_limit
    )
    features = _model_features(pilot)
    dense_preprocessor = _make_preprocessor(
        dense=True,
        feature_columns=features.columns.tolist(),
    )
    started = time.perf_counter()
    transformed = _dense_array(dense_preprocessor.fit_transform(features))
    elapsed = time.perf_counter() - started
    measured_bytes = int(transformed.nbytes)
    bytes_per_row = measured_bytes / max(len(pilot), 1)
    safety_bytes = memory_budget_mb * 1024 * 1024 / safety_factor
    safe_rows = max(1, int(safety_bytes / max(bytes_per_row, 1)))
    output = min(maximum_rows, safe_rows)
    return {
        "pilot_rows": int(len(pilot)),
        "transformed_columns": int(transformed.shape[1]),
        "transformed_bytes": measured_bytes,
        "bytes_per_row": bytes_per_row,
        "memory_budget_mb": memory_budget_mb,
        "safety_factor": safety_factor,
        "selected_max_rows": output,
        "pilot_transform_seconds": elapsed,
    }


def _baseline_predictions(
    train: pd.DataFrame,
    target: pd.DataFrame,
    global_mean: float | None = None,
) -> dict[str, np.ndarray]:
    mean = float(train["Rating"].mean()) if global_mean is None else global_mean
    wine_stats = train.groupby("WineID")["Rating"].agg(["mean", "count"])
    joined = target[["WineID"]].join(wine_stats, on="WineID")
    support = joined["count"].fillna(0).to_numpy(dtype=float)
    wine_mean = joined["mean"].fillna(mean).to_numpy(dtype=float)
    regularized = mean + support / (support + 10.0) * (wine_mean - mean)
    return {
        "GlobalMean": np.full(len(target), mean, dtype=float),
        "RegularizedWineMean": regularized,
    }


def _seen_wines_map(
    history: pd.DataFrame,
    target_users: pd.Series,
) -> dict[object, set[object]]:
    target_ids = set(target_users.dropna().unique())
    relevant = history.loc[
        history["UserID"].isin(target_ids), ["UserID", "WineID"]
    ].drop_duplicates()
    return {
        user_id: set(group["WineID"].tolist())
        for user_id, group in relevant.groupby("UserID", sort=False)
    }


def _collaborative_evaluation_rows(
    frame: pd.DataFrame,
    max_users: int = 100,
) -> pd.DataFrame:
    selected_users = frame["UserID"].drop_duplicates().head(max_users)
    return frame[frame["UserID"].isin(selected_users)].copy()


def _save_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_training(
    data_root: Path = PROCESSED_DIR.parent,
    max_training_rows: int | None = 5_000,
    max_evaluation_rows: int = 2_000,
    memory_budget_mb: int = 384,
    memory_limit: str = "768MB",
    seed: int = 42,
    cv_splits: int = 2,
) -> dict[str, object]:
    train_path = data_root / "train" / "part-000.parquet"
    validation_path = data_root / "validation" / "part-000.parquet"
    test_path = data_root / "test" / "part-000.parquet"
    for path in (train_path, validation_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing split {path}. Run prepare_modeling_data before training."
            )

    sample_sizing = estimate_safe_training_rows(
        train_path,
        memory_budget_mb=memory_budget_mb,
        maximum_rows=max_training_rows or 50_000,
        seed=seed,
        memory_limit=memory_limit,
    )
    selected_rows = min(
        max_training_rows or sample_sizing["selected_max_rows"],
        sample_sizing["selected_max_rows"],
    )
    train_sample_path = data_root / "interim" / "train_sample.parquet"
    validation_sample_path = data_root / "interim" / "validation_sample.parquet"
    train = _sample_frame(
        train_path, train_sample_path, selected_rows, seed, memory_limit
    ).sort_values(["Date", "RatingID"], kind="stable").reset_index(drop=True)
    validation = _sample_frame(
        validation_path,
        validation_sample_path,
        max_evaluation_rows,
        seed,
        memory_limit,
    )
    if len(train) < max(4, cv_splits + 1):
        raise ValueError(
            f"Training sample has {len(train)} rows; at least {cv_splits + 1} are required"
        )
    y_train = train["Rating"].astype(float)
    x_train = _model_features(train)
    x_validation = _model_features(validation)
    validation_results: dict[str, dict[str, object]] = {}
    best_parameters: dict[str, dict[str, object]] = {}
    folds = _time_ordered_cv(train, n_splits=cv_splits)
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)

    catalog_path = PROCESSED_DIR / "catalog.parquet"
    if catalog_path.is_file():
        catalog_size = int(
            pd.read_parquet(catalog_path, columns=["WineID"])["WineID"].nunique()
        )
    else:
        catalog_size = int(
            pd.concat([train["WineID"], validation["WineID"]]).nunique()
        )
    validation_seen = _seen_wines_map(train, validation["UserID"])
    baseline_validation = _baseline_predictions(train, validation)
    for name, predictions in baseline_validation.items():
        validation_results[name] = {
            **evaluate_predictions(
                validation,
                predictions,
                catalog_size=catalog_size,
                seen_wines=validation_seen,
            ),
            "model_type": "baseline",
        }

    models = create_model_pipelines(
        random_state=seed,
        feature_columns=x_train.columns.tolist(),
    )
    for name, (pipeline, parameter_grid) in models.items():
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring=scorer,
            cv=folds,
            n_jobs=1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(x_train, y_train)
        validation_predictions = search.best_estimator_.predict(x_validation)
        validation_results[name] = {
            **evaluate_predictions(
                validation,
                validation_predictions,
                catalog_size=catalog_size,
                seen_wines=validation_seen,
            ),
            "model_type": "supervised",
            "best_cv_mae": float(-search.best_score_),
        }
        best_parameters[name] = search.best_params_
        del search
        gc.collect()

    selected_model = min(
        MODEL_NAMES,
        key=lambda name: float(validation_results[name]["mae"]),
    )
    collaborative_validation = _collaborative_evaluation_rows(validation)
    collaborative_validation_model = UserCollaborativeFilter(n_neighbors=30).fit(train)
    collaborative_validation_predictions = (
        collaborative_validation_model.predict_pairs(
            collaborative_validation["UserID"],
            collaborative_validation["WineID"],
        )
    )
    validation_results["CollaborativeFiltering"] = {
        **evaluate_predictions(
            collaborative_validation,
            collaborative_validation_predictions,
            catalog_size=catalog_size,
            seen_wines=_seen_wines_map(train, collaborative_validation["UserID"]),
        ),
        "model_type": "collaborative",
        "users_sampled": int(collaborative_validation["UserID"].nunique()),
        "training_scope": "reproducible train sample",
    }

    train_validation = pd.concat([train, validation], ignore_index=True)
    x_train_validation = _model_features(train_validation)
    y_train_validation = train_validation["Rating"].astype(float)
    test_sample_path = data_root / "interim" / "test_sample.parquet"
    test = _sample_frame(
        test_path,
        test_sample_path,
        max_evaluation_rows,
        seed,
        memory_limit,
    )
    x_test = _model_features(test)
    test_seen = _seen_wines_map(train_validation, test["UserID"])

    test_results: dict[str, dict[str, object]] = {}
    baseline_train_validation = _baseline_predictions(train_validation, test)
    for name, predictions in baseline_train_validation.items():
        test_results[name] = evaluate_predictions(
            test,
            predictions,
            catalog_size=catalog_size,
            seen_wines=test_seen,
        )
        test_results[name]["model_type"] = "baseline"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    feature_importances = {}
    for index, name in enumerate(MODEL_NAMES, start=1):
        pipeline, _ = models[name]
        pipeline.set_params(**best_parameters[name])
        pipeline.fit(x_train_validation, y_train_validation)
        test_predictions = pipeline.predict(x_test)
        test_results[name] = evaluate_predictions(
            test,
            test_predictions,
            catalog_size=catalog_size,
            seen_wines=test_seen,
        )
        test_results[name]["model_type"] = "supervised"
        importance = extract_feature_importance(pipeline)
        if not importance.empty:
            feature_importances[name] = importance
        joblib.dump(pipeline, MODELS_DIR / f"trained_model_{index}.joblib", compress=3)
        models[name] = (None, {})
        del pipeline
        gc.collect()

    collaborative_test = _collaborative_evaluation_rows(test)
    collaborative_test_model = UserCollaborativeFilter(n_neighbors=30).fit(
        train_validation
    )
    collaborative_test_predictions = collaborative_test_model.predict_pairs(
        collaborative_test["UserID"],
        collaborative_test["WineID"],
    )
    test_results["CollaborativeFiltering"] = {
        **evaluate_predictions(
            collaborative_test,
            collaborative_test_predictions,
            catalog_size=catalog_size,
            seen_wines=_seen_wines_map(
                train_validation, collaborative_test["UserID"]
            ),
        ),
        "model_type": "collaborative",
        "users_sampled": int(collaborative_test["UserID"].nunique()),
        "training_scope": "reproducible train+validation sample",
    }

    selected_index = MODEL_NAMES.index(selected_model) + 1
    selected_path = MODELS_DIR / f"trained_model_{selected_index}.joblib"
    shutil.copy2(selected_path, MODELS_DIR / "final_model.joblib")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    write_evaluation_reports(validation_results, test_results, REPORTS_DIR)
    write_feature_importance(feature_importances, REPORTS_DIR)
    summary = {
        "selected_model": selected_model,
        "selection_metric": "validation MAE",
        "sample_sizing": sample_sizing,
        "sample_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "best_parameters": best_parameters,
        "validation_metrics": validation_results,
        "test_metrics": test_results,
        "test_accessed_after_validation_selection": True,
    }
    _save_json(summary, REPORTS_DIR / "model_comparison.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and train the wine recommender.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-training-rows", type=int, default=5_000)
    parser.add_argument("--max-evaluation-rows", type=int, default=2_000)
    parser.add_argument("--memory-budget-mb", type=int, default=384)
    parser.add_argument("--memory-limit", default="768MB")
    args = parser.parse_args()
    prepare_modeling_data(memory_limit=args.memory_limit)
    if not args.prepare_only:
        run_training(
            max_training_rows=args.max_training_rows,
            max_evaluation_rows=args.max_evaluation_rows,
            memory_budget_mb=args.memory_budget_mb,
            memory_limit=args.memory_limit,
        )


if __name__ == "__main__":
    main()
