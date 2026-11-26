import pandas as pd

from mysumiller_recommender.training import (
    EXCLUDED_PREDICTORS,
    MODEL_NAMES,
    _make_preprocessor,
    _model_features,
    _time_ordered_cv,
    create_model_pipelines,
)


def test_five_configured_pipelines_and_model_families():
    pipelines = create_model_pipelines()

    assert tuple(pipelines) == MODEL_NAMES
    assert len(pipelines) == 5


def test_model_features_exclude_identifiers_target_and_date():
    frame = pd.DataFrame(
        {
            "UserID": [1],
            "WineID": [2],
            "RatingID": [3],
            "Rating": [4.5],
            "Date": ["2020-01-01"],
            "Acidity": ["High"],
            "ABV": [13.0],
        }
    )

    result = _model_features(frame)

    assert set(result.columns) == {"Acidity", "ABV"}
    assert EXCLUDED_PREDICTORS.isdisjoint(result.columns)


def test_preprocessor_uses_multilabel_tokens_and_bounds_categories():
    frame = pd.DataFrame(
        {
            "ABV": [12.0, 13.0, 14.0],
            "Acidity": ["High", "Medium", "Low"],
            "RegionID": [1, 2, 3],
            "GrapesTokens": ["Cabernet|Merlot", "Merlot", "Chardonnay"],
            "HarmonizeTokens": ["Beef", "Fish", "Pasta"],
            "VintagesTokens": ["2020|2019", "2018", "N.V."],
        }
    )
    transformed = _make_preprocessor(
        dense=True,
        feature_columns=frame.columns.tolist(),
    ).fit_transform(frame)

    assert transformed.shape[0] == 3
    assert transformed.shape[1] > 3


def test_temporal_cv_never_splits_same_day_between_folds():
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2012-01-01",
                    "2012-01-01",
                    "2013-01-01",
                    "2014-01-01",
                    "2015-01-01",
                    "2016-01-01",
                    "2017-01-01",
                    "2018-01-01",
                ]
            )
        }
    )

    for train_indices, validation_indices in _time_ordered_cv(frame, n_splits=3):
        assert frame.loc[train_indices, "Date"].max() < frame.loc[
            validation_indices, "Date"
        ].min()
