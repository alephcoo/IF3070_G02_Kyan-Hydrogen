import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .regression import RANDOM_STATE, RegressionPreprocessor, TARGET_COL


POSITION_COL = "posisi_utama"


class PositionAwareRegressionEnsemble:
    def __init__(self, min_position_samples=200, random_state=RANDOM_STATE):
        if min_position_samples < 1:
            raise ValueError("min_position_samples must be positive")
        self.min_position_samples = min_position_samples
        self.random_state = random_state
        self.preprocessor_ = None
        self.missing_columns_ = None
        self.hist_gradient_boosting_ = None
        self.extra_trees_ = None
        self.position_models_ = {}
        self.target_scaler_ = None
        self.mlp_ = None
        self.target_min_ = None
        self.target_max_ = None

    def _transform(self, frame):
        X, _ = self.preprocessor_.transform(frame)
        indicators = frame[self.missing_columns_].isna().to_numpy(dtype=np.float64)
        return np.column_stack([X, indicators])

    def fit(self, train_frame):
        if TARGET_COL not in train_frame or POSITION_COL not in train_frame:
            raise ValueError(f"Training data must include {TARGET_COL} and {POSITION_COL}")
        if train_frame[TARGET_COL].isna().any():
            raise ValueError("The target column must not contain missing values")

        self.preprocessor_ = RegressionPreprocessor().fit(train_frame)
        self.missing_columns_ = [
            column
            for column in self.preprocessor_.numeric_columns_
            if train_frame[column].isna().any()
        ]
        X = self._transform(train_frame)
        y = pd.to_numeric(train_frame[TARGET_COL], errors="raise").to_numpy(
            dtype=np.float64
        )
        self.target_min_ = float(np.min(y))
        self.target_max_ = float(np.max(y))

        self.hist_gradient_boosting_ = HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=self.random_state,
        ).fit(X, y)
        self.extra_trees_ = ExtraTreesRegressor(
            n_estimators=400,
            max_features=0.9,
            n_jobs=-1,
            random_state=self.random_state,
        ).fit(X, y)

        self.position_models_ = {}
        positions = train_frame[POSITION_COL]
        for position, count in positions.value_counts(dropna=True).items():
            if count < self.min_position_samples:
                continue
            mask = positions.eq(position).to_numpy()
            self.position_models_[position] = Ridge(alpha=0.01).fit(X[mask], y[mask])

        self.target_scaler_ = StandardScaler().fit(y.reshape(-1, 1))
        y_scaled = self.target_scaler_.transform(y.reshape(-1, 1)).ravel()
        self.mlp_ = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            alpha=0.01,
            learning_rate_init=0.001,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=25,
            validation_fraction=0.1,
            random_state=self.random_state,
        ).fit(X, y_scaled)
        return self

    def predict(self, frame):
        if self.preprocessor_ is None:
            raise RuntimeError("Fit the ensemble before predicting")
        if POSITION_COL not in frame:
            raise ValueError(f"Prediction data must include {POSITION_COL}")

        X = self._transform(frame)
        tree_prediction = (
            0.6 * self.hist_gradient_boosting_.predict(X)
            + 0.4 * self.extra_trees_.predict(X)
        )
        position_prediction = tree_prediction.copy()
        positions = frame[POSITION_COL]
        for position, model in self.position_models_.items():
            mask = positions.eq(position).to_numpy()
            if mask.any():
                position_prediction[mask] = model.predict(X[mask])

        scaled_prediction = self.mlp_.predict(X).reshape(-1, 1)
        mlp_prediction = self.target_scaler_.inverse_transform(
            scaled_prediction
        ).ravel()
        prediction = (
            0.7 * position_prediction
            + 0.1 * mlp_prediction
            + 0.2 * tree_prediction
        )
        prediction = np.clip(prediction, self.target_min_, self.target_max_)
        if not np.isfinite(prediction).all():
            raise ValueError("Predictions must contain only finite values")
        return prediction
