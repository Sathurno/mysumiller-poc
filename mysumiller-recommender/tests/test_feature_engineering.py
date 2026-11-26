import pandas as pd

from mysumiller_recommender.feature_engineering import add_point_in_time_features


def test_point_in_time_features_exclude_target_day(tmp_path):
    source = tmp_path / "events.parquet"
    output = tmp_path / "features.parquet"
    pd.DataFrame(
        {
            "RatingID": [1, 2, 3],
            "UserID": [7, 7, 7],
            "WineID": [101, 102, 103],
            "Rating": [5.0, 1.0, 4.0],
            "Date": pd.to_datetime(
                ["2020-01-01 09:00:00", "2020-01-01 17:00:00", "2020-01-02 09:00:00"]
            ),
            "Acidity": ["High", "High", "High"],
            "Body": ["Full", "Light", "Full"],
            "Type": ["Red", "White", "Red"],
            "Country": ["A", "B", "A"],
        }
    ).to_parquet(source, index=False)

    add_point_in_time_features(source, output, memory_limit="128MB")
    result = pd.read_parquet(output).sort_values("RatingID").reset_index(drop=True)

    assert result.loc[0, "UserHistoryCount"] == 0
    assert result.loc[1, "UserHistoryCount"] == 0
    assert result.loc[2, "UserHistoryCount"] == 2
    assert result.loc[2, "UserHistoryMean"] == 3.0
    assert result.loc[2, "UserAcidityMean"] == 3.0
    assert result.loc[2, "WinePriorCount"] == 0
