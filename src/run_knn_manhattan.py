"""Optional NumPy KNN for the phishing competition, using weighted Manhattan distance."""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .base import BaseModel
from .preprocessing import (
    ID_COL,
    Preprocessor,
    classification_data_dir,
    drop_duplicates_train,
    load_data,
    prepare,
)
from .submission import check_against_sample, make_submission


class WeightedManhattanKNN(BaseModel):
    """Weight standardized features by their training association with the label."""

    def __init__(self, n_neighbors=21, batch_size=16, random_state=42):
        super().__init__(random_state=random_state)
        if n_neighbors < 1 or batch_size < 1:
            raise ValueError("n_neighbors and batch_size must be positive")
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.feature_weights_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < self.n_neighbors:
            raise ValueError("X and y must have enough matching training rows")
        if not np.isfinite(X).all() or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Expected finite feature values and binary labels 0 and 1")

        # With standardized features, absolute covariance ranks label association.
        strength = np.abs(X.T @ (y - y.mean())) / len(y)
        largest = strength.max(initial=0)
        self.feature_weights_ = strength / largest if largest else np.ones(X.shape[1])
        self._train_features = X * self.feature_weights_
        self._train_labels = y.copy()
        return self

    def predict_proba(self, X):
        if self.feature_weights_ is None:
            raise RuntimeError("Fit the model before predicting")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_weights_) or not np.isfinite(X).all():
            raise ValueError("Prediction rows must match the finite training features")

        scaled = X * self.feature_weights_
        positive = np.empty(len(X))
        for start in range(0, len(scaled), self.batch_size):
            batch = scaled[start : start + self.batch_size]
            differences = batch[:, None, :] - self._train_features[None, :, :]
            np.abs(differences, out=differences)
            distances = differences.sum(axis=2)
            nearest = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
            distances = np.take_along_axis(distances, nearest, axis=1)

            # When exact matches exist, only those matches vote for the row.
            matches = distances == 0
            weights = np.divide(1, distances, out=np.zeros_like(distances), where=~matches)
            rows_with_matches = matches.any(axis=1)
            weights[rows_with_matches] = matches[rows_with_matches]
            votes = weights * self._train_labels[nearest]
            positive[start : start + len(batch)] = votes.sum(axis=1) / weights.sum(axis=1)
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def run():
    root = Path(__file__).resolve().parents[1]
    data = classification_data_dir(root)
    train_path, test_path = data / "train.csv", data / "test.csv"
    X_train, y_train, X_val, y_val, *_ = prepare(train_path, test_path)
    model = WeightedManhattanKNN().fit(X_train, y_train)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"ROC AUC validasi 80/20: {auc:.6f}")

    train, test = load_data(train_path, test_path)
    train = drop_duplicates_train(train)
    preprocessor = Preprocessor().fit(train)
    X_full, y_full = preprocessor.transform(train)
    X_test, _ = preprocessor.transform(test)
    model.fit(X_full, y_full)
    output = root / "output" / "submission_knn_manhattan.csv"
    candidate = make_submission(model, X_test, test[ID_COL].to_numpy(), path=output)
    check_against_sample(candidate, sample_path=data / "sample_submission.csv")
    print(f"CSV kandidat: {output.relative_to(root)} ({len(candidate)} baris)")


if __name__ == "__main__":
    run()
