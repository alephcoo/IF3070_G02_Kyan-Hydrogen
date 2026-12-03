import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.regression import (
    LinearRegressionScratch,
    RegressionPositionFeatureEngineer,
    RegressionPreprocessor,
)


def sample_frame(n):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "id": np.arange(n),
            "reaksi": rng.integers(30, 95, size=n),
            "potensi": rng.integers(30, 95, size=n),
            "ketenangan": rng.integers(25, 95, size=n),
            "usia": rng.integers(17, 40, size=n),
            "reputasi_internasional": rng.integers(1, 5, size=n),
            "visi": rng.integers(20, 95, size=n),
            "umpan_pendek": rng.integers(20, 95, size=n),
            "level_liga": rng.integers(1, 5, size=n),
            "kontrol_bola": rng.integers(20, 95, size=n),
            "akselerasi": rng.integers(20, 95, size=n),
            "nilai_pasar": rng.integers(100, 100000, size=n),
            "gaji": rng.integers(100, 10000, size=n),
            "klausul_pelepasan": rng.integers(1000, 100000, size=n),
            "kesadaran_menjaga": rng.integers(20, 95, size=n),
            "posisi_utama": rng.choice(["ST", "CB", "GK"], size=n),
            "kaki_dominan": rng.choice(["kiri", "kanan"], size=n),
            "tipe_badan": rng.choice(["kurus", "sedang", "besar"], size=n),
            "target": rng.integers(47, 92, size=n),
        }
    )
    return frame


def test_position_feature_engineering_builds_one_penalized_design():
    frame = sample_frame(40)
    train, validation = frame.iloc[:32], frame.iloc[32:]
    preprocessor = RegressionPreprocessor().fit(train)
    X_train, _ = preprocessor.transform(train)
    X_validation, _ = preprocessor.transform(validation)

    engineer = RegressionPositionFeatureEngineer(min_position_samples=5).fit(
        X_train, preprocessor, train
    )
    train_features = engineer.transform(X_train, train)
    validation_features = engineer.transform(X_validation, validation)

    assert validation_features.shape[1] == train_features.shape[1]
    assert engineer.penalty_weights_.shape == (train_features.shape[1],)
    assert np.any(engineer.penalty_weights_ == 0.0)
    assert np.isfinite(train_features).all()
    assert np.isfinite(validation_features).all()


def test_scratch_regression_accepts_unpenalized_features():
    X = np.linspace(-1.0, 1.0, 80)[:, None]
    y = 4.0 * X[:, 0] + 7.0
    model = LinearRegressionScratch(
        penalty="l2", alpha=1.0, learning_rate=0.03, max_iter=5000
    ).fit(X, y, penalty_weights=np.array([0.0]))

    assert abs(model.coef_[0] - 4.0) < 0.002


if __name__ == "__main__":
    test_position_feature_engineering_builds_one_penalized_design()
    test_scratch_regression_accepts_unpenalized_features()
    print("OK: semua tes regresi lolos")
