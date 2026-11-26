import numpy as np

from mysumiller_recommender.evaluation import ranking_metrics, regression_metrics


def test_regression_metrics_report_mae_and_rmse():
    result = regression_metrics([1, 3, 5], [2, 2, 4])

    assert result["mae"] == 1.0
    assert np.isclose(result["rmse"], 1.0)


def test_ranking_metrics_are_averaged_per_user():
    result = ranking_metrics(
        users=[10, 10, 10, 20, 20],
        wines=[1, 2, 3, 4, 5],
        actual=[5, 1, 4, 2, 5],
        predicted=[4.9, 4.0, 3.0, 3.0, 5.0],
        k=1,
        relevance_threshold=4,
        catalog_size=10,
    )

    assert result["precision_at_1"] == 1.0
    assert result["recall_at_1"] == 0.75
    assert result["ndcg_at_1"] == 1.0
    assert result["coverage"] == 0.2
    assert result["users_evaluated"] == 2
