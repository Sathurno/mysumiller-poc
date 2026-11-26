import pandas as pd

from mysumiller_recommender.data_processing import (
    build_enriched_interactions,
    create_user_history_sample,
    prepare_catalog,
)


def test_user_sample_preserves_all_ratings_for_selected_users(tmp_path):
    source = tmp_path / "ratings.csv"
    output = tmp_path / "sample.csv"
    ratings = pd.DataFrame(
        [
            {
                "RatingID": user * 10 + number,
                "UserID": user,
                "WineID": 10 + number,
                "Vintage": "N.V." if number == 1 else "2019",
                "Rating": 4.0,
                "Date": f"2020-01-0{number + 1}",
            }
            for user in range(1, 21)
            for number in range(2)
        ]
    )
    ratings.to_csv(source, index=False)
    count = create_user_history_sample(source, output, divisor=2, memory_limit="128MB")
    sample = pd.read_csv(output)

    assert 0 < count < len(ratings)
    assert count == len(sample)
    assert set(sample["RatingID"]) == set(
        ratings.loc[ratings["UserID"].isin(sample["UserID"]), "RatingID"]
    )
    assert "N.V." in set(sample["Vintage"])


def _catalog_frame():
    return pd.DataFrame(
        {
            "WineID": [10, 11],
            "WineName": ["Wine A", "Wine B"],
            "Type": ["Red", "White"],
            "Elaborate": ["Varietal/100%", "Blend"],
            "Grapes": ["['Cabernet']", "['Chardonnay']"],
            "Harmonize": ["['Beef']", "['Fish']"],
            "ABV": [13.5, 12.0],
            "Body": ["Full", "Light"],
            "Acidity": ["High", "Medium"],
            "Code": ["US", "FR"],
            "Country": ["United States", "France"],
            "RegionID": [1, 2],
            "RegionName": ["Region A", "Region B"],
            "WineryID": [101, 102],
            "WineryName": ["Winery A", "Winery B"],
            "Website": ["https://a.example", "https://b.example"],
            "Vintages": ["[2020, 2019]", "['N.V.']"],
        }
    )


def test_catalog_processing_preserves_source_fields_and_adds_tokens(tmp_path):
    source = tmp_path / "catalog.csv"
    output = tmp_path / "catalog.parquet"
    _catalog_frame().to_csv(source, index=False)

    path, summary = prepare_catalog(source, output)
    result = pd.read_parquet(path)

    assert summary["rows"] == 2
    assert "Acidity" in result.columns
    assert "Grapes" in result.columns
    assert result.loc[0, "GrapesTokens"] == "Cabernet"
    assert result.loc[0, "GrapeCount"] == 1


def test_enrichment_joins_all_ratings_to_catalog(tmp_path):
    catalog_csv = tmp_path / "catalog.csv"
    catalog_parquet = tmp_path / "catalog.parquet"
    ratings_csv = tmp_path / "ratings.csv"
    output = tmp_path / "enriched.parquet"
    _catalog_frame().to_csv(catalog_csv, index=False)
    prepare_catalog(catalog_csv, catalog_parquet)
    pd.DataFrame(
        {
            "RatingID": [1, 2],
            "UserID": [5, 5],
            "WineID": [10, 11],
            "Vintage": [2020, 2019],
            "Rating": [4.5, 3.5],
            "Date": ["2019-01-01 12:00:00", "2020-01-01 12:00:00"],
        }
    ).to_csv(ratings_csv, index=False)

    path, summary = build_enriched_interactions(
        ratings_csv, catalog_parquet, output, memory_limit="128MB"
    )
    result = pd.read_parquet(path)

    assert summary["rows"] == 2
    assert summary["unmatched_wine_ids"] == 0
    assert {"RatingID", "UserID", "WineID", "Date", "Acidity", "GrapesTokens"} <= set(
        result.columns
    )
    assert result["source"].unique().tolist() == ["X-Wines"]
