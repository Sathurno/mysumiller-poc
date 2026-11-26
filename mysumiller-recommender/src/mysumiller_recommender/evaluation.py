from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("actual and predicted must be non-empty arrays of equal length")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("actual and predicted must contain only finite values")
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "rows_evaluated": int(y_true.size),
    }


def ranking_metrics(
    users: Sequence[object],
    wines: Sequence[object],
    actual: Sequence[float],
    predicted: Sequence[float],
    k: int = 10,
    relevance_threshold: float = 4.0,
    catalog_size: int | None = None,
    seen_wines: Mapping[object, set[object]] | None = None,
) -> dict[str, float | int]:
    lengths = {len(users), len(wines), len(actual), len(predicted)}
    if len(lengths) != 1 or len(users) == 0:
        raise ValueError("ranking inputs must have equal, non-zero lengths")
    if k < 1:
        raise ValueError("k must be positive")
    if catalog_size is not None and catalog_size < 1:
        raise ValueError("catalog_size must be positive when provided")

    frame = pd.DataFrame(
        {"user": users, "wine": wines, "actual": actual, "predicted": predicted}
    )
    if frame[["actual", "predicted"]].isna().any().any():
        raise ValueError("ranking inputs cannot contain missing ratings or scores")

    precision_values = []
    recall_values = []
    ndcg_values = []
    recommended_wines: set[object] = set()
    candidate_count = 0
    for user, group in frame.groupby("user", sort=False, dropna=False):
        if seen_wines and user in seen_wines:
            group = group[~group["wine"].isin(seen_wines[user])]
        if group.empty:
            continue
        candidate_count += len(group)
        ranked = group.sort_values(
            ["predicted", "wine"], ascending=[False, True], kind="stable"
        )
        top = ranked.head(k)
        relevant = group["actual"] >= relevance_threshold
        hits = int((top["actual"] >= relevance_threshold).sum())
        relevant_count = int(relevant.sum())
        precision_values.append(hits / min(k, len(group)))
        recall_values.append(hits / relevant_count if relevant_count else 0.0)
        discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
        dcg = float(
            np.sum((top["actual"].to_numpy() >= relevance_threshold).astype(float) * discounts)
        )
        ideal_hits = min(k, relevant_count)
        ideal_dcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_hits + 2))))
        ndcg_values.append(dcg / ideal_dcg if ideal_dcg else 0.0)
        recommended_wines.update(top["wine"].tolist())

    if not precision_values:
        raise ValueError("No users have unevaluated candidate wines")
    result: dict[str, float | int] = {
        f"precision_at_{k}": float(np.mean(precision_values)),
        f"recall_at_{k}": float(np.mean(recall_values)),
        f"ndcg_at_{k}": float(np.mean(ndcg_values)),
        "users_evaluated": len(precision_values),
        "candidate_rows": candidate_count,
        "unique_wines_recommended": len(recommended_wines),
    }
    if catalog_size is not None:
        result["coverage"] = len(recommended_wines) / catalog_size
    return result


def evaluate_predictions(
    frame: pd.DataFrame,
    predicted: Sequence[float],
    catalog_size: int,
    k: int = 10,
    relevance_threshold: float = 4.0,
    seen_wines: Mapping[object, set[object]] | None = None,
) -> dict[str, float | int]:
    required = {"UserID", "WineID", "Rating"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Evaluation data is missing columns: {missing}")
    result: dict[str, float | int] = regression_metrics(
        frame["Rating"].to_numpy(), predicted
    )
    result.update(
        ranking_metrics(
            users=frame["UserID"].tolist(),
            wines=frame["WineID"].tolist(),
            actual=frame["Rating"].tolist(),
            predicted=predicted,
            k=k,
            relevance_threshold=relevance_threshold,
            catalog_size=catalog_size,
            seen_wines=seen_wines,
        )
    )
    return result


def extract_feature_importance(pipeline) -> pd.DataFrame:
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        method = "tree_importance"
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float).reshape(-1))
        method = "absolute_coefficient"
    else:
        return pd.DataFrame(columns=["feature", "importance", "method"])
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    if len(names) != len(values):
        raise ValueError("Transformed feature names do not match model importance values")
    return (
        pd.DataFrame({"feature": names, "importance": values, "method": method})
        .sort_values("importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def write_evaluation_reports(
    validation_results: Mapping[str, Mapping[str, object]],
    test_results: Mapping[str, Mapping[str, object]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {"split": split, "model": model, **dict(metrics)}
        for split, result_set in (
            ("validation", validation_results),
            ("test", test_results),
        )
        for model, metrics in result_set.items()
    ]
    metrics_frame = pd.DataFrame(records)
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "metrics.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    supervised = metrics_frame[metrics_frame["model_type"] == "supervised"]
    if supervised.empty:
        return
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric, title in (
        (axes[0], "mae", "Mean absolute error"),
        (axes[1], "rmse", "Root mean squared error"),
    ):
        for split in ("validation", "test"):
            subset = supervised[supervised["split"] == split]
            axis.plot(subset["model"], subset[metric], marker="o", label=split)
        axis.set_title(title)
        axis.set_ylabel("Rating points")
        axis.tick_params(axis="x", rotation=45)
        axis.legend()
    figure.tight_layout()
    figure_path = output_dir / "figures" / "model_metrics.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def write_feature_importance(
    model_importances: Mapping[str, pd.DataFrame],
    output_dir: Path,
    top_n: int = 20,
) -> None:
    non_empty = []
    for model_name, frame in model_importances.items():
        if frame.empty:
            continue
        top = frame.head(top_n).copy()
        top.insert(0, "model", model_name)
        non_empty.append(top)
    if not non_empty:
        return
    importance = pd.concat(non_empty, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_names = importance["model"].unique()
    figure, axes = plt.subplots(
        len(model_names), 1, figsize=(10, max(4, 3 * len(model_names))), squeeze=False
    )
    for axis, model_name in zip(axes[:, 0], model_names):
        subset = importance[importance["model"] == model_name].sort_values(
            "importance", ascending=True
        )
        axis.barh(subset["feature"], subset["importance"])
        axis.set_title(f"{model_name}: top feature signals")
    figure.tight_layout()
    figure_path = output_dir / "figures" / "feature_importance.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
