import pickle
from numbers import Integral

import numpy as np
import pandas as pd

from .base import BaseModel


TARGET_COL = "target"
ID_COL = "id"
POSITION_COL = "posisi_utama"
RANDOM_STATE = 42


class RegressionPreprocessor:
    """Impute, encode, and standardize regression features using train statistics."""

    def __init__(self, target=TARGET_COL, id_col=ID_COL):
        self.target = target
        self.id_col = id_col
        self.numeric_columns_ = None
        self.categorical_columns_ = None
        self.numeric_medians_ = None
        self.category_levels_ = None
        self.feature_columns_ = None
        self.mean_ = None
        self.std_ = None

    def _features(self, frame):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        excluded = [column for column in (self.target, self.id_col) if column in frame]
        return frame.drop(columns=excluded)

    def _encode(self, frame):
        features = self._features(frame).reindex(
            columns=self.numeric_columns_ + self.categorical_columns_
        )
        numeric = features[self.numeric_columns_].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.fillna(self.numeric_medians_)

        encoded = [numeric]
        if self.categorical_columns_:
            categorical = features[self.categorical_columns_].fillna("__missing__").astype(str)
            for column in self.categorical_columns_:
                categorical[column] = pd.Categorical(
                    categorical[column],
                    categories=self.category_levels_[column],
                )
            dummies = pd.get_dummies(categorical, dtype=float)
            encoded.append(dummies)
        else:
            dummies = pd.DataFrame(index=features.index)

        result = pd.concat(encoded, axis=1).reindex(
            columns=self.feature_columns_, fill_value=0.0
        )
        return result.astype(float)

    def fit(self, train_frame):
        features = self._features(train_frame)
        self.numeric_columns_ = list(features.select_dtypes(include=[np.number]).columns)
        self.categorical_columns_ = [
            column for column in features.columns if column not in self.numeric_columns_
        ]
        if not self.numeric_columns_ and not self.categorical_columns_:
            raise ValueError("At least one feature column is required")

        numeric = features[self.numeric_columns_].apply(pd.to_numeric, errors="coerce")
        self.numeric_medians_ = numeric.median().fillna(0.0)
        self.category_levels_ = {}
        for column in self.categorical_columns_:
            values = features[column].fillna("__missing__").astype(str)
            self.category_levels_[column] = sorted(values.unique().tolist())

        encoded = self._encode(train_frame)
        self.feature_columns_ = list(encoded.columns)
        self.mean_ = encoded.mean()
        self.std_ = encoded.std(ddof=0).replace(0.0, 1.0)
        return self

    def transform(self, frame):
        if self.feature_columns_ is None:
            raise RuntimeError("Fit the preprocessor before transforming data")
        encoded = self._encode(frame)
        X = ((encoded - self.mean_) / self.std_).to_numpy(dtype=np.float64)
        y = (
            pd.to_numeric(frame[self.target], errors="raise").to_numpy(dtype=np.float64)
            if self.target in frame.columns
            else None
        )
        if not np.isfinite(X).all() or (y is not None and not np.isfinite(y).all()):
            raise ValueError("Features and target must contain only finite values")
        return X, y

    def fit_transform(self, train_frame):
        return self.fit(train_frame).transform(train_frame)

    def save(self, filepath):
        with open(filepath, "wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, filepath):
        with open(filepath, "rb") as file:
            return pickle.load(file)


class RegressionPositionFeatureEngineer:
    LOG_COLUMNS = ("nilai_pasar", "gaji", "klausul_pelepasan")
    POLYNOMIAL_COLUMNS = (
        "reaksi",
        "potensi",
        "ketenangan",
        "usia",
        "reputasi_internasional",
        "visi",
        "umpan_pendek",
        "level_liga",
        "kontrol_bola",
        "akselerasi",
    )

    def __init__(self, min_position_samples=200):
        if not isinstance(min_position_samples, Integral) or min_position_samples < 1:
            raise ValueError("min_position_samples must be a positive integer")
        self.min_position_samples = int(min_position_samples)
        self.feature_columns_ = None
        self.feature_indices_ = None
        self.position_indices_ = None
        self.numeric_mean_ = None
        self.numeric_std_ = None
        self.missing_columns_ = None
        self.positions_ = None
        self.groups_ = None
        self.baseline_position_ = None
        self.base_feature_count_ = None
        self.penalty_weights_ = None

    def _base_features(self, X, frame):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns_):
            raise ValueError("X must match the fitted preprocessing feature columns")
        if len(frame) != len(X) or POSITION_COL not in frame:
            raise ValueError("frame must match X and include the position column")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        features = [X[:, self.feature_indices_]]
        if self.missing_columns_:
            features.append(
                frame.reindex(columns=self.missing_columns_)
                .isna()
                .to_numpy(dtype=np.float64)
            )
        indices = {name: index for index, name in enumerate(self.feature_columns_)}
        for column in self.LOG_COLUMNS:
            if column in indices:
                index = indices[column]
                raw = X[:, index] * self.numeric_std_[column] + self.numeric_mean_[column]
                features.append(np.log1p(np.clip(raw, 0.0, None))[:, None])
        selected = [
            indices[column]
            for column in self.POLYNOMIAL_COLUMNS
            if column in indices
        ]
        if selected:
            features.append(X[:, selected] ** 2)
        return np.column_stack(features)

    def _position_groups(self, frame):
        values = frame[POSITION_COL].fillna("__missing__").astype(str)
        return values.where(values.isin(self.positions_), "__other__").to_numpy()

    def fit(self, X, preprocessor, frame):
        if preprocessor.feature_columns_ is None:
            raise RuntimeError("Fit the preprocessor before feature engineering")
        if POSITION_COL not in frame:
            raise ValueError("Training data must include the position column")

        self.feature_columns_ = list(preprocessor.feature_columns_)
        self.position_indices_ = [
            index
            for index, name in enumerate(self.feature_columns_)
            if name.startswith(f"{POSITION_COL}_")
        ]
        self.feature_indices_ = [
            index
            for index in range(len(self.feature_columns_))
            if index not in self.position_indices_
        ]
        self.numeric_mean_ = preprocessor.mean_.to_dict()
        self.numeric_std_ = preprocessor.std_.to_dict()
        self.missing_columns_ = [
            column
            for column in preprocessor.numeric_columns_ + preprocessor.categorical_columns_
            if column != POSITION_COL and frame[column].isna().any()
        ]

        position_values = frame[POSITION_COL].fillna("__missing__").astype(str)
        counts = position_values.value_counts()
        self.positions_ = counts[counts >= self.min_position_samples].index.tolist()
        if not self.positions_:
            raise ValueError("No position has enough training samples")
        self.baseline_position_ = counts.idxmax()
        self.groups_ = list(self.positions_)
        if position_values.isin(self.positions_).sum() < len(frame):
            self.groups_.append("__other__")

        base_features = self._base_features(X, frame)
        self.base_feature_count_ = base_features.shape[1]
        penalty_weights = []
        for group in self.groups_:
            if group != self.baseline_position_:
                penalty_weights.append(0.0)
            penalty_weights.extend([1.0] * self.base_feature_count_)
        self.penalty_weights_ = np.asarray(penalty_weights, dtype=np.float64)
        return self

    def transform(self, X, frame):
        if self.penalty_weights_ is None:
            raise RuntimeError("Fit the feature engineer before transforming data")
        base_features = self._base_features(X, frame)
        groups = self._position_groups(frame)
        features = []
        for group in self.groups_:
            mask = groups == group
            if group != self.baseline_position_:
                features.append(mask.astype(np.float64)[:, None])
            features.append(base_features * mask[:, None])
        transformed = np.column_stack(features)
        if not np.isfinite(transformed).all():
            raise ValueError("Engineered features must contain only finite values")
        return transformed


def split_regression_data(
    frame, val_size=0.2, random_state=RANDOM_STATE, target=TARGET_COL
):
    """Split labeled data before fitting any preprocessing statistics."""
    from sklearn.model_selection import train_test_split

    if target not in frame.columns:
        raise ValueError("The training frame must contain the target column")
    if not 0.0 < val_size < 1.0:
        raise ValueError("val_size must be between 0 and 1")
    train_frame, val_frame = train_test_split(
        frame, test_size=val_size, random_state=random_state
    )
    return train_frame.reset_index(drop=True), val_frame.reset_index(drop=True)


class LinearRegressionScratch(BaseModel):
    """Linear regression optimized with batch or mini-batch gradient descent."""

    def __init__(
        self,
        penalty="none",
        alpha=0.01,
        learning_rate=0.01,
        max_iter=5000,
        batch_size=None,
        tol=1e-8,
        random_state=RANDOM_STATE,
        optimizer="gradient",
    ):
        super().__init__(random_state=random_state)
        if penalty not in ("none", "l1", "l2"):
            raise ValueError("penalty must be 'none', 'l1', or 'l2'")
        if optimizer not in ("gradient", "nesterov"):
            raise ValueError("optimizer must be 'gradient' or 'nesterov'")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if batch_size is not None and (
            not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer or None")
        if tol < 0:
            raise ValueError("tol must be non-negative")

        self.penalty = penalty
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.batch_size = batch_size
        self.tol = float(tol)
        self.optimizer = optimizer
        self.coef_ = None
        self.intercept_ = None
        self.penalty_weights_ = None
        self.loss_history_ = []

    def _objective(self, X, y):
        residual = X @ self.coef_ + self.intercept_ - y
        objective = 0.5 * np.mean(residual**2)
        if self.penalty == "l1":
            objective += self.alpha * np.sum(
                self.penalty_weights_ * np.abs(self.coef_)
            )
        elif self.penalty == "l2":
            objective += 0.5 * self.alpha * np.sum(
                self.penalty_weights_ * self.coef_**2
            )
        return float(objective)

    def fit(self, X, y, penalty_weights=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty feature matrix")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one target for each row in X")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values")
        if penalty_weights is None:
            self.penalty_weights_ = np.ones(X.shape[1], dtype=np.float64)
        else:
            self.penalty_weights_ = np.asarray(penalty_weights, dtype=np.float64)
            if (
                self.penalty_weights_.shape != (X.shape[1],)
                or not np.isfinite(self.penalty_weights_).all()
                or np.any(self.penalty_weights_ < 0)
            ):
                raise ValueError(
                    "penalty_weights must be a finite non-negative value per feature"
                )
        if self.optimizer == "nesterov":
            if self.penalty != "l2" or self.batch_size is not None:
                raise ValueError("Nesterov optimization requires full-batch L2 regression")
            return self._fit_nesterov(X, y)

        self.coef_ = np.zeros(X.shape[1], dtype=np.float64)
        self.intercept_ = float(np.mean(y))
        self.loss_history_ = []
        batch_size = min(self.batch_size or len(X), len(X))
        rng = np.random.default_rng(self.random_state)
        stable_epochs = 0
        previous_loss = None

        for _ in range(self.max_iter):
            if batch_size < len(X):
                order = rng.permutation(len(X))
            else:
                order = np.arange(len(X))

            for start in range(0, len(X), batch_size):
                indices = order[start : start + batch_size]
                batch_X = X[indices]
                residual = batch_X @ self.coef_ + self.intercept_ - y[indices]
                gradient = batch_X.T @ residual / len(indices)
                if self.penalty == "l2":
                    gradient += self.alpha * self.penalty_weights_ * self.coef_

                self.coef_ -= self.learning_rate * gradient
                self.intercept_ -= self.learning_rate * float(np.mean(residual))
                if self.penalty == "l1":
                    threshold = self.learning_rate * self.alpha
                    self.coef_ = np.sign(self.coef_) * np.maximum(
                        np.abs(self.coef_) - threshold * self.penalty_weights_, 0.0
                    )

            loss = self._objective(X, y)
            self.loss_history_.append(loss)
            if previous_loss is not None and abs(previous_loss - loss) <= self.tol * max(
                1.0, previous_loss
            ):
                stable_epochs += 1
                if stable_epochs >= 10:
                    break
            else:
                stable_epochs = 0
            previous_loss = loss

        self.n_iter_ = len(self.loss_history_)
        return self

    def _fit_nesterov(self, X, y):
        feature_mean = X.mean(axis=0)
        target_mean = float(np.mean(y))
        centered_X = X - feature_mean
        centered_y = y - target_mean
        gram = centered_X.T @ centered_X / len(X)
        target_projection = centered_X.T @ centered_y / len(X)
        hessian = gram + self.alpha * np.diag(self.penalty_weights_)
        largest_eigenvalue = float(np.linalg.eigvalsh(hessian)[-1])
        if not np.isfinite(largest_eigenvalue) or largest_eigenvalue <= 0.0:
            raise ValueError("The feature matrix must have a positive finite curvature")

        self.coef_ = np.zeros(X.shape[1], dtype=np.float64)
        accelerated = self.coef_.copy()
        acceleration = 1.0
        target_variance = float(np.mean(centered_y**2))
        self.loss_history_ = []
        stable_iterations = 0
        previous_loss = None

        for _ in range(self.max_iter):
            gradient = (
                gram @ accelerated
                - target_projection
                + self.alpha * self.penalty_weights_ * accelerated
            )
            updated = accelerated - gradient / largest_eigenvalue
            next_acceleration = (1.0 + np.sqrt(1.0 + 4.0 * acceleration**2)) / 2.0
            next_accelerated = updated + (
                (acceleration - 1.0) / next_acceleration
            ) * (updated - self.coef_)

            residual_loss = (
                target_variance
                - 2.0 * float(updated @ target_projection)
                + float(updated @ gram @ updated)
            )
            loss = 0.5 * max(residual_loss, 0.0) + 0.5 * self.alpha * float(
                np.sum(self.penalty_weights_ * updated**2)
            )
            if previous_loss is not None and loss > previous_loss:
                next_accelerated = updated.copy()
                next_acceleration = 1.0
            self.coef_ = updated
            accelerated = next_accelerated
            acceleration = next_acceleration
            self.loss_history_.append(loss)

            if previous_loss is not None and abs(previous_loss - loss) <= self.tol * max(
                1.0, previous_loss
            ):
                stable_iterations += 1
                if stable_iterations >= 10:
                    break
            else:
                stable_iterations = 0
            previous_loss = loss

        self.intercept_ = target_mean - float(feature_mean @ self.coef_)
        self.n_iter_ = len(self.loss_history_)
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Fit the model before predicting")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.coef_):
            raise ValueError("X must have the same feature columns as the training matrix")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        return X @ self.coef_ + self.intercept_


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length")
    if len(y_true) == 0 or not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Targets and predictions must be non-empty and finite")

    residual = y_true - y_pred
    total = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - np.sum(residual**2) / total if total else 0.0
    return {
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "R2": float(r2),
    }
