import pandas as pd
import pytest

from mysumiller_recommender.demo import historical_candidates, score_candidates


class RecordingModel:
    def predict(self, features):
        assert "Rating" not in features
        assert "UserID" not in features
        return features["ABV"].to_numpy() / 4


def test_historical_demo_filters_seen_wines_and_sorts_predictions():
    history = pd.DataFrame(
        {"UserID": [1], "WineID": [10], "Date": ["2020-06-01"]}
    )
    test = pd.DataFrame(
        {
            "RatingID": [1, 2, 3, 4, 5],
            "UserID": [1, 1, 1, 1, 2],
            "WineID": [10, 11, 12, 11, 99],
            "Date": ["2021-01-01", "2021-02-01", "2021-03-01", "2021-04-01", "2021-01-01"],
            "Rating": [3.0, 4.0, 2.0, 5.0, 5.0],
            "ABV": [12.0, 12.0, 16.0, 14.0, 12.0],
        }
    )
    candidates = historical_candidates(history, test, 1)
    result = score_candidates(RecordingModel(), candidates)

    assert result["WineID"].tolist() == [12, 11]
    assert result["ErrorAbsoluto"].tolist() == [2.0, 1.0]
    assert result["RatingID"].tolist() == [3, 2]


def test_historical_demo_rejects_empty_candidates():
    with pytest.raises(ValueError, match="No hay vinos"):
        score_candidates(RecordingModel(), pd.DataFrame())
