import pandas as pd

from mysumiller_recommender.recommenders.collaborative_filtering import (
    UserCollaborativeFilter,
)


def test_collaborative_filter_excludes_wines_already_seen():
    interactions = pd.DataFrame(
        {
            "UserID": [1, 1, 2, 2],
            "WineID": [10, 11, 10, 12],
            "Rating": [5.0, 2.0, 5.0, 4.5],
        }
    )
    model = UserCollaborativeFilter(n_neighbors=1).fit(interactions)

    recommendations = model.recommend(1, n=5)

    assert recommendations[0][0] == 12
    assert 10 not in {wine_id for wine_id, _ in recommendations}
    assert 11 not in {wine_id for wine_id, _ in recommendations}
    assert 1.0 <= recommendations[0][1] <= 5.0
