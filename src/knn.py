"""K-nearest neighbors classification with NumPy."""

from numbers import Integral

import numpy as np

from .base import BaseModel


class KNN(BaseModel):
    """Use Euclidean distance and uniform votes among the nearest neighbors.

    A distance tie favors the earlier training row. A vote tie favors the
    first class in the sorted class order used for probability columns.
    """

    def __init__(self, n_neighbors=5, batch_size=128, random_state=42):
        super().__init__(random_state=random_state)
        if not isinstance(n_neighbors, Integral) or isinstance(n_neighbors, bool) or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.classes_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] == 0 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be a feature matrix and y must have one label per row")
        if len(X) < self.n_neighbors:
            raise ValueError("n_neighbors cannot exceed the number of training rows")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        self.classes_, self._train_labels = np.unique(y, return_inverse=True)
        self._train_features = X.copy()
        self._train_norms = np.sum(self._train_features**2, axis=1)
        return self

    def predict_proba(self, X):
        if self.classes_ is None:
            raise RuntimeError("Fit the KNN model before predicting")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self._train_features.shape[1]:
            raise ValueError("X must have the same feature columns as the training matrix")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        probabilities = np.empty((len(X), len(self.classes_)))
        for start in range(0, len(X), self.batch_size):
            batch = X[start : start + self.batch_size]
            # Squared distance gives the same ranking as Euclidean distance.
            squared_distances = (
                np.sum(batch**2, axis=1)[:, None]
                + self._train_norms[None, :]
                - 2 * (batch @ self._train_features.T)
            )
            np.maximum(squared_distances, 0, out=squared_distances)
            nearest = np.argsort(squared_distances, axis=1, kind="stable")[:, : self.n_neighbors]
            votes = self._train_labels[nearest]
            for index in range(len(self.classes_)):
                probabilities[start : start + len(batch), index] = (votes == index).mean(axis=1)
        return probabilities

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
