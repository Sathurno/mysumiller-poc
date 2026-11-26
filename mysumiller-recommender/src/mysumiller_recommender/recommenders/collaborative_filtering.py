from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


class UserCollaborativeFilter:
    """User-user cosine similarity over sparse explicit wine ratings."""

    def __init__(self, n_neighbors: int = 30, min_common_users: int = 1) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be positive")
        if min_common_users < 1:
            raise ValueError("min_common_users must be positive")
        self.n_neighbors = n_neighbors
        self.min_common_users = min_common_users
        self.user_ids: list[int] = []
        self.wine_ids: list[int] = []
        self.user_to_index: dict[int, int] = {}
        self.wine_to_index: dict[int, int] = {}
        self.matrix: csr_matrix | None = None
        self.similarity_matrix: csr_matrix | None = None
        self.neighbors: NearestNeighbors | None = None
        self.global_mean = 0.0
        self.user_means: dict[int, float] = {}
        self.wine_means: dict[int, float] = {}
        self._neighbor_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, interactions: pd.DataFrame) -> "UserCollaborativeFilter":
        required = {"UserID", "WineID", "Rating"}
        missing = sorted(required - set(interactions.columns))
        if missing:
            raise ValueError(f"Interactions are missing columns: {missing}")
        data = interactions.loc[:, ["UserID", "WineID", "Rating"]].dropna()
        if data.empty:
            raise ValueError("At least one valid interaction is required")
        data["UserID"] = data["UserID"].astype("int64")
        data["WineID"] = data["WineID"].astype("int64")
        data["Rating"] = pd.to_numeric(data["Rating"], errors="raise")
        data = data.groupby(["UserID", "WineID"], as_index=False)["Rating"].mean()

        self.user_ids = sorted(data["UserID"].unique().tolist())
        self.wine_ids = sorted(data["WineID"].unique().tolist())
        self.user_to_index = {value: index for index, value in enumerate(self.user_ids)}
        self.wine_to_index = {value: index for index, value in enumerate(self.wine_ids)}
        rows = data["UserID"].map(self.user_to_index).to_numpy()
        columns = data["WineID"].map(self.wine_to_index).to_numpy()
        values = data["Rating"].to_numpy(dtype=np.float32)
        self.matrix = csr_matrix(
            (values, (rows, columns)),
            shape=(len(self.user_ids), len(self.wine_ids)),
            dtype=np.float32,
        )
        self.user_means = data.groupby("UserID")["Rating"].mean().to_dict()
        centered_values = np.asarray(
            [
                rating - self.user_means[int(user_id)]
                for user_id, rating in zip(data["UserID"], values)
            ],
            dtype=np.float32,
        )
        self.similarity_matrix = csr_matrix(
            (centered_values, (rows, columns)),
            shape=(len(self.user_ids), len(self.wine_ids)),
            dtype=np.float32,
        )
        self.global_mean = float(data["Rating"].mean())
        self.wine_means = data.groupby("WineID")["Rating"].mean().to_dict()
        self.neighbors = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_neighbors=min(self.n_neighbors + 1, len(self.user_ids)),
        ).fit(self.similarity_matrix)
        self._neighbor_cache.clear()
        return self

    def _neighbor_ratings(self, user_id: int) -> tuple[np.ndarray, np.ndarray]:
        if self.matrix is None or self.similarity_matrix is None or self.neighbors is None:
            raise RuntimeError("Call fit before requesting recommendations")
        user_index = self.user_to_index.get(int(user_id))
        if user_index is None:
            return np.array([], dtype=int), np.array([], dtype=float)
        if int(user_id) in self._neighbor_cache:
            return self._neighbor_cache[int(user_id)]
        count = min(self.n_neighbors + 1, len(self.user_ids))
        distances, indices = self.neighbors.kneighbors(
            self.similarity_matrix.getrow(user_index), n_neighbors=count
        )
        neighbor_weights = []
        neighbor_indices = []
        for distance, index in zip(distances[0], indices[0]):
            if index == user_index:
                continue
            weight = max(0.0, 1.0 - float(distance))
            if weight > 0:
                neighbor_indices.append(int(index))
                neighbor_weights.append(weight)
        result = np.asarray(neighbor_indices), np.asarray(neighbor_weights)
        self._neighbor_cache[int(user_id)] = result
        return result

    def seen_wines(self, user_id: int) -> set[int]:
        if self.matrix is None:
            raise RuntimeError("Call fit before requesting user history")
        user_index = self.user_to_index.get(int(user_id))
        if user_index is None:
            return set()
        return {
            self.wine_ids[index]
            for index in self.matrix.getrow(user_index).indices
        }

    def predict(self, user_id: int, wine_id: int) -> float:
        if self.matrix is None:
            raise RuntimeError("Call fit before requesting predictions")
        wine_index = self.wine_to_index.get(int(wine_id))
        if wine_index is None:
            return self.wine_means.get(int(wine_id), self.global_mean)
        neighbor_indices, weights = self._neighbor_ratings(int(user_id))
        weighted_residual = 0.0
        total_weight = 0.0
        support = 0
        for neighbor_index, weight in zip(neighbor_indices, weights):
            rating = float(self.matrix[int(neighbor_index), wine_index])
            if rating:
                neighbor_user_id = self.user_ids[int(neighbor_index)]
                weighted_residual += (
                    rating - self.user_means[neighbor_user_id]
                ) * float(weight)
                total_weight += float(weight)
                support += 1
        if support >= self.min_common_users and total_weight > 0:
            target_mean = self.user_means.get(int(user_id), self.global_mean)
            return float(
                np.clip(target_mean + weighted_residual / total_weight, 1.0, 5.0)
            )
        return self.wine_means.get(int(wine_id), self.global_mean)

    def predict_pairs(
        self,
        users: Iterable[int],
        wines: Iterable[int],
    ) -> np.ndarray:
        user_values = list(users)
        wine_values = list(wines)
        if len(user_values) != len(wine_values):
            raise ValueError("users and wines must have equal lengths")
        return np.asarray(
            [
                self.predict(int(user_id), int(wine_id))
                for user_id, wine_id in zip(user_values, wine_values)
            ],
            dtype=float,
        )

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_wines: Iterable[int] = (),
    ) -> list[tuple[int, float]]:
        if n < 1:
            raise ValueError("n must be positive")
        if self.matrix is None:
            raise RuntimeError("Call fit before requesting recommendations")
        user_index = self.user_to_index.get(int(user_id))
        if user_index is None:
            return sorted(
                self.wine_means.items(), key=lambda item: (-item[1], item[0])
            )[:n]

        excluded = set(int(wine_id) for wine_id in exclude_wines)
        excluded.update(
            self.wine_ids[index] for index in self.matrix.getrow(user_index).indices
        )
        neighbor_indices, weights = self._neighbor_ratings(user_id)
        if not len(neighbor_indices):
            scores = self.wine_means.items()
        else:
            weighted_residuals: dict[int, float] = {}
            total_weights: dict[int, float] = {}
            support_counts: dict[int, int] = {}
            for neighbor_index, weight in zip(neighbor_indices, weights):
                row = self.matrix.getrow(int(neighbor_index))
                neighbor_user_id = self.user_ids[int(neighbor_index)]
                for item_index, rating in zip(row.indices, row.data):
                    wine_id = self.wine_ids[int(item_index)]
                    if wine_id in excluded:
                        continue
                    weighted_residuals[wine_id] = (
                        weighted_residuals.get(wine_id, 0.0)
                        + (float(rating) - self.user_means[neighbor_user_id])
                        * float(weight)
                    )
                    total_weights[wine_id] = (
                        total_weights.get(wine_id, 0.0) + float(weight)
                    )
                    support_counts[wine_id] = support_counts.get(wine_id, 0) + 1
            scores = (
                (
                    wine_id,
                    float(
                        np.clip(
                            self.user_means[int(user_id)]
                            + weighted_residuals[wine_id] / total_weights[wine_id],
                            1.0,
                            5.0,
                        )
                    ),
                )
                for wine_id in weighted_residuals
                if support_counts[wine_id] >= self.min_common_users
            )
        return sorted(
            (
                (int(wine_id), float(score))
                for wine_id, score in scores
                if int(wine_id) not in excluded
            ),
            key=lambda item: (-item[1], item[0]),
        )[:n]
