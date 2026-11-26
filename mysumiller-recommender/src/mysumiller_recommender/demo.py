import pandas as pd

from .training import _model_features


def historical_candidates(
    history: pd.DataFrame,
    test: pd.DataFrame,
    user_id: int,
) -> pd.DataFrame:
    """Keep the first observed test encounter with each previously unseen wine."""
    earlier = history.loc[history["UserID"] == user_id]
    later = test.loc[test["UserID"] == user_id].copy()
    if later.empty:
        return later
    interactions = pd.concat(
        [earlier[["WineID", "Date"]], later[["WineID", "Date"]]],
        ignore_index=True,
    )
    interactions["day"] = pd.to_datetime(interactions["Date"]).dt.normalize()
    first_days = interactions.groupby("WineID")["day"].min()
    later["day"] = pd.to_datetime(later["Date"]).dt.normalize()
    later = later[later["day"].eq(later["WineID"].map(first_days))]
    return (
        later.sort_values(["Date", "RatingID"], kind="stable")
        .drop_duplicates("WineID", keep="first")
        .drop(columns="day")
    )


def score_candidates(model, candidates: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        raise ValueError("No hay vinos nuevos disponibles para este usuario.")
    result = candidates.copy()
    result["Prediccion"] = model.predict(_model_features(candidates))
    result["ErrorAbsoluto"] = (result["Rating"] - result["Prediccion"]).abs()
    return result.sort_values(
        ["Prediccion", "WineID"], ascending=[False, True], kind="stable"
    )
