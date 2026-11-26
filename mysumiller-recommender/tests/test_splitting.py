import pandas as pd
import pytest

from mysumiller_recommender.splitting import create_temporal_splits, create_stratified_sample


def test_temporal_splits_keep_all_rows_in_expected_periods(tmp_path):
    source = tmp_path / "features.parquet"
    output = tmp_path / "splits"
    pd.DataFrame(
        {
            "RatingID": [1, 2, 3, 4],
            "UserID": [1, 1, 2, 2],
            "WineID": [10, 11, 12, 13],
            "Rating": [4.0, 3.0, 5.0, 2.0],
            "Date": pd.to_datetime(
                ["2019-12-31", "2020-01-01", "2020-10-10", "2021-11-02"]
            ),
            "UserHistoryCount": [0, 1, 0, 2],
        }
    ).to_parquet(source, index=False)

    counts = create_temporal_splits(source, output, memory_limit="128MB")

    assert counts == {"train": 1, "validation": 2, "test": 1}
    assert len(pd.read_parquet(output / "train" / "part-000.parquet")) == 1
    assert len(pd.read_parquet(output / "validation" / "part-000.parquet")) == 2
    assert len(pd.read_parquet(output / "test" / "part-000.parquet")) == 1


def test_temporal_splits_reject_dates_outside_supported_range(tmp_path):
    source = tmp_path / "features.parquet"
    pd.DataFrame(
        {
            "RatingID": [1],
            "UserID": [1],
            "WineID": [10],
            "Rating": [4.0],
            "Date": pd.to_datetime(["2022-01-01"]),
        }
    ).to_parquet(source, index=False)

    with pytest.raises(ValueError, match="outside"):
        create_temporal_splits(source, tmp_path / "splits", memory_limit="128MB")


def test_stratified_sample_is_reproducible_and_bounded(tmp_path):
    source = tmp_path / "train.parquet"
    output_one = tmp_path / "one.parquet"
    output_two = tmp_path / "two.parquet"
    pd.DataFrame(
        {
            "RatingID": range(100),
            "UserID": [i % 5 for i in range(100)],
            "WineID": [1000 + i for i in range(100)],
            "Rating": [float(i % 5 + 1) for i in range(100)],
            "Date": pd.to_datetime(["2019-01-01"] * 100),
            "UserHistoryCount": [i % 4 for i in range(100)],
        }
    ).to_parquet(source, index=False)

    create_stratified_sample(source, output_one, max_rows=17, seed=5, memory_limit="128MB")
    create_stratified_sample(source, output_two, max_rows=17, seed=5, memory_limit="128MB")
    first = pd.read_parquet(output_one).sort_values("RatingID").reset_index(drop=True)
    second = pd.read_parquet(output_two).sort_values("RatingID").reset_index(drop=True)

    assert len(first) == 17
    pd.testing.assert_frame_equal(first, second)
