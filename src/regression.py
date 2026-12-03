import pickle
from numbers import Integral

import numpy as np
import pandas as pd

from .base import BaseModel


TARGET_COL = "target"
ID_COL = "id"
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


class RegressionFeatureEngineer:
    """Create standardized nonlinear features for one linear regression model."""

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
    POSITION_INTERACTION_COLUMNS = (
        "reaksi",
        "potensi",
        "ketenangan",
        "reputasi_internasional",
        "kesadaran_menjaga",
        "visi",
        "penyelesaian",
        "umpan_pendek",
        "umpan_panjang",
        "kekuatan_tembakan",
        "akselerasi",
        "intersepsi",
        "tekel_berdiri",
        "akurasi_sundulan",
        "kiper_refleks",
        "kiper_posisi",
        "kiper_menangkap",
        "kiper_menyelam",
    )

    def __init__(self):
        self.feature_columns_ = None
        self.numeric_mean_ = None
        self.numeric_std_ = None
        self.feature_mean_ = None
        self.feature_std_ = None

    def _expand(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns_):
            raise ValueError("X must match the fitted preprocessing feature columns")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")

        indices = {name: index for index, name in enumerate(self.feature_columns_)}
        features = [X]
        for column in self.LOG_COLUMNS:
            if column in indices:
                index = indices[column]
                raw = X[:, index] * self.numeric_std_[index] + self.numeric_mean_[index]
                features.append(np.log1p(np.clip(raw, 0.0, None))[:, None])

        selected = [
            indices[column]
            for column in self.POLYNOMIAL_COLUMNS
            if column in indices
        ]
        for index in selected:
            features.append((X[:, index] ** 2)[:, None])
        for left in range(len(selected)):
            for right in range(left + 1, len(selected)):
                features.append((X[:, selected[left]] * X[:, selected[right]])[:, None])

        positions = [
            index
            for index, name in enumerate(self.feature_columns_)
            if name.startswith("posisi_utama_")
        ]
        position_features = [
            indices[column]
            for column in self.POSITION_INTERACTION_COLUMNS
            if column in indices
        ]
        for position in positions:
            for feature in position_features:
                features.append((X[:, position] * X[:, feature])[:, None])
        return np.column_stack(features)

    def fit(self, X, preprocessor):
        if preprocessor.feature_columns_ is None:
            raise RuntimeError("Fit the preprocessor before feature engineering")
        self.feature_columns_ = list(preprocessor.feature_columns_)
        self.numeric_mean_ = preprocessor.mean_.to_numpy(dtype=np.float64)
        self.numeric_std_ = preprocessor.std_.to_numpy(dtype=np.float64)
        expanded = self._expand(X)
        self.feature_mean_ = expanded.mean(axis=0)
        self.feature_std_ = expanded.std(axis=0)
        self.feature_std_[self.feature_std_ == 0.0] = 1.0
        return self

    def transform(self, X):
        if self.feature_mean_ is None:
            raise RuntimeError("Fit the feature engineer before transforming data")
        expanded = self._expand(X)
        transformed = (expanded - self.feature_mean_) / self.feature_std_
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
    ):
        super().__init__(random_state=random_state)
        if penalty not in ("none", "l1", "l2"):
            raise ValueError("penalty must be 'none', 'l1', or 'l2'")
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
        self.coef_ = None
        self.intercept_ = None
        self.loss_history_ = []

    def _objective(self, X, y):
        residual = X @ self.coef_ + self.intercept_ - y
        objective = 0.5 * np.mean(residual**2)
        if self.penalty == "l1":
            objective += self.alpha * np.sum(np.abs(self.coef_))
        elif self.penalty == "l2":
            objective += 0.5 * self.alpha * np.sum(self.coef_**2)
        return float(objective)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty feature matrix")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one target for each row in X")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values")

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
                    gradient += self.alpha * self.coef_

                self.coef_ -= self.learning_rate * gradient
                self.intercept_ -= self.learning_rate * float(np.mean(residual))
                if self.penalty == "l1":
                    threshold = self.learning_rate * self.alpha
                    self.coef_ = np.sign(self.coef_) * np.maximum(
                        np.abs(self.coef_) - threshold, 0.0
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
