import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.regression import RegressionFeatureEngineer, RegressionPreprocessor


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


def test_feature_engineering_uses_fitted_training_schema():
    frame = sample_frame(40)
    train, validation = frame.iloc[:32], frame.iloc[32:]
    preprocessor = RegressionPreprocessor().fit(train)
    X_train, _ = preprocessor.transform(train)
    X_validation, _ = preprocessor.transform(validation)

    engineer = RegressionFeatureEngineer().fit(X_train, preprocessor)
    train_features = engineer.transform(X_train)
    validation_features = engineer.transform(X_validation)

    assert train_features.shape[1] > X_train.shape[1]
    assert validation_features.shape == (len(validation), train_features.shape[1])
    assert np.isfinite(train_features).all()
    assert np.isfinite(validation_features).all()


def test_feature_engineering_rejects_unfitted_or_mismatched_input():
    engineer = RegressionFeatureEngineer()
    try:
        engineer.transform(np.zeros((2, 1)))
        raise AssertionError("transform harus menolak feature engineer yang belum di-fit")
    except RuntimeError:
        pass

    frame = sample_frame(12)
    preprocessor = RegressionPreprocessor().fit(frame)
    X, _ = preprocessor.transform(frame)
    engineer.fit(X, preprocessor)
    try:
        engineer.transform(X[:, :-1])
        raise AssertionError("transform harus menolak jumlah fitur yang berbeda")
    except ValueError:
        pass


if __name__ == "__main__":
    test_feature_engineering_uses_fitted_training_schema()
    test_feature_engineering_rejects_unfitted_or_mismatched_input()
    print("OK: semua tes regresi lolos")
