import argparse
import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.regression import (
    ID_COL,
    LinearRegressionScratch,
    RANDOM_STATE,
    RegressionPositionFeatureEngineer,
    RegressionPreprocessor,
    TARGET_COL,
    regression_metrics,
    split_regression_data,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]


def save_validation_plots(
    y_true, y_pred, output_dir, filename="regression_validation.png"
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_true, y_pred, alpha=0.35, s=12)
    lower = min(float(np.min(y_true)), float(np.min(y_pred)))
    upper = max(float(np.max(y_true)), float(np.max(y_pred)))
    axes[0].plot([lower, upper], [lower, upper], color="red", linestyle="--")
    axes[0].set(title="Prediksi vs aktual", xlabel="Rating aktual", ylabel="Rating prediksi")

    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.35, s=12)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set(title="Residual", xlabel="Rating prediksi", ylabel="Aktual - prediksi")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close(fig)


def run(data_dir=None, output_dir=None):
    data_dir = Path(data_dir) if data_dir else PROJECT_DIR / "data" / "regression"
    output_dir = Path(output_dir) if output_dir else PROJECT_DIR / "output"
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    sample_path = os.path.join(data_dir, "sample_submission.csv")
    train_frame = pd.read_csv(train_path)
    test_frame = pd.read_csv(test_path)
    if TARGET_COL not in train_frame or ID_COL not in train_frame or ID_COL not in test_frame:
        raise ValueError("CSV harus memiliki kolom target pada train dan id pada kedua file")
    if train_frame[TARGET_COL].isna().any():
        raise ValueError("Kolom target tidak boleh memiliki nilai kosong")

    os.makedirs(output_dir, exist_ok=True)
    fit_frame, validation_frame = split_regression_data(train_frame)
    preprocessor = RegressionPreprocessor().fit(fit_frame)
    X_train, y_train = preprocessor.transform(fit_frame)
    X_validation, y_validation = preprocessor.transform(validation_frame)

    position_name = "Scratch Position Polynomial L2"
    position_feature_engineer = RegressionPositionFeatureEngineer().fit(
        X_train, preprocessor, fit_frame
    )
    X_train_position = position_feature_engineer.transform(X_train, fit_frame)
    X_validation_position = position_feature_engineer.transform(
        X_validation, validation_frame
    )
    position_regularization = 0.03
    position_model = LinearRegressionScratch(
        penalty="l2",
        alpha=position_regularization / len(y_train),
        learning_rate=0.01,
        max_iter=40000,
        tol=1e-11,
        random_state=RANDOM_STATE,
        optimizer="nesterov",
    ).fit(
        X_train_position,
        y_train,
        penalty_weights=position_feature_engineer.penalty_weights_,
    )
    position_prediction = np.clip(
        position_model.predict(X_validation_position),
        np.min(y_train),
        np.max(y_train),
    )

    results_frame = pd.DataFrame(
        [{"Model": position_name, **regression_metrics(y_validation, position_prediction)}]
    )
    results_frame.to_csv(
        os.path.join(output_dir, "regression_validation.csv"), index=False
    )
    print(results_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    submission_model_name = position_name
    save_validation_plots(y_validation, position_prediction, output_dir)
    best_model = position_model

    full_preprocessor = RegressionPreprocessor().fit(train_frame)
    X_full, y_full = full_preprocessor.transform(train_frame)
    X_test, _ = full_preprocessor.transform(test_frame)
    full_feature_engineer = RegressionPositionFeatureEngineer().fit(
        X_full, full_preprocessor, train_frame
    )
    X_full = full_feature_engineer.transform(X_full, train_frame)
    X_test = full_feature_engineer.transform(X_test, test_frame)
    best_model.alpha = position_regularization / len(y_full)
    best_model.fit(
        X_full,
        y_full,
        penalty_weights=full_feature_engineer.penalty_weights_,
    )
    test_prediction = np.clip(
        best_model.predict(X_test), np.min(y_full), np.max(y_full)
    )

    pipeline_path = os.path.join(output_dir, "regression_pipeline.pkl")
    with open(pipeline_path, "wb") as file:
        pickle.dump(
            {
                "preprocessor": full_preprocessor,
                "feature_engineer": full_feature_engineer,
                "model": best_model,
            },
            file,
        )
    best_model.save(os.path.join(output_dir, "regression_model.pkl"))

    submission = pd.DataFrame(
        {ID_COL: test_frame[ID_COL], TARGET_COL: test_prediction}
    )
    if os.path.isfile(sample_path):
        sample = pd.read_csv(sample_path)
        if list(submission.columns) != list(sample.columns):
            raise ValueError("Kolom submission tidak sesuai sample_submission.csv")
        if not submission[ID_COL].equals(sample[ID_COL]):
            raise ValueError("Urutan id tidak sesuai sample_submission.csv")
    submission_path = os.path.join(output_dir, "submission_regression.csv")
    submission.to_csv(submission_path, index=False)
    print(f"Model submission (single scratch model): {submission_model_name}")
    print(f"Submission tersimpan: {submission_path}")


def main():
    parser = argparse.ArgumentParser(description="EDA dan eksperimen regresi rating pemain")
    parser.add_argument(
        "--data-dir",
        default=str(PROJECT_DIR / "data" / "regression"),
        help="Direktori berisi train/test/sample CSV",
    )
    parser.add_argument(
        "--output-dir", default=str(PROJECT_DIR / "output")
    )
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
