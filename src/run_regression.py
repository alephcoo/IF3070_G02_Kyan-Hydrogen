import argparse
import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from src.regression import (
    ID_COL,
    LinearRegressionScratch,
    RANDOM_STATE,
    RegressionFeatureEngineer,
    RegressionPreprocessor,
    TARGET_COL,
    regression_metrics,
    split_regression_data,
)
from src.regression_ensemble import PositionAwareRegressionEnsemble

PROJECT_DIR = Path(__file__).resolve().parents[1]


def save_eda_plots(train_frame, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    fig, axis = plt.subplots(figsize=(8, 5))
    train_frame[TARGET_COL].hist(bins=25, ax=axis)
    axis.set(title="Distribusi rating pemain", xlabel="Rating", ylabel="Jumlah pemain")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "regression_target_distribution.png"), dpi=150)
    plt.close(fig)

    missing = train_frame.isna().mean().sort_values(ascending=False).head(15)
    missing = missing[missing > 0]
    if not missing.empty:
        fig, axis = plt.subplots(figsize=(9, 5))
        missing.sort_values().plot.barh(ax=axis)
        axis.set(title="Fitur dengan nilai hilang terbanyak", xlabel="Proporsi hilang")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "regression_missing_values.png"), dpi=150)
        plt.close(fig)

    numeric = train_frame.select_dtypes(include=[np.number]).drop(
        columns=[ID_COL], errors="ignore"
    )
    correlation = numeric.corr()[TARGET_COL].drop(TARGET_COL).dropna()
    selected = correlation.reindex(correlation.abs().sort_values(ascending=False).head(15).index)
    fig, axis = plt.subplots(figsize=(9, 6))
    selected.sort_values().plot.barh(ax=axis)
    axis.set(title="Korelasi fitur numerik dengan rating", xlabel="Korelasi Pearson")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "regression_target_correlation.png"), dpi=150)
    plt.close(fig)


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
    save_eda_plots(fit_frame, output_dir)
    preprocessor = RegressionPreprocessor().fit(fit_frame)
    X_train, y_train = preprocessor.transform(fit_frame)
    X_validation, y_validation = preprocessor.transform(validation_frame)

    regularization = 0.01
    extra_trees = ExtraTreesRegressor(
        n_estimators=400,
        max_features=0.9,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    hist_gradient_boosting = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )
    candidates = [
        (
            "Scratch Gradient Descent",
            LinearRegressionScratch(learning_rate=0.01, max_iter=5000),
        ),
        (
            "Scratch L1",
            LinearRegressionScratch(
                penalty="l1", alpha=regularization, learning_rate=0.01, max_iter=5000
            ),
        ),
        (
            "Scratch L2",
            LinearRegressionScratch(
                penalty="l2", alpha=regularization, learning_rate=0.01, max_iter=5000
            ),
        ),
        ("sklearn LinearRegression", LinearRegression()),
        ("sklearn Ridge", Ridge(alpha=regularization * len(y_train))),
        ("sklearn Lasso", Lasso(alpha=regularization, max_iter=10000, tol=1e-4)),
        ("sklearn ExtraTrees", extra_trees),
        ("sklearn HistGradientBoosting", hist_gradient_boosting),
        (
            "HistGradientBoosting + ExtraTrees",
            VotingRegressor(
                estimators=[
                    ("hist_gradient_boosting", hist_gradient_boosting),
                    ("extra_trees", extra_trees),
                ],
                weights=[0.6, 0.4],
            ),
        ),
    ]

    results = []
    predictions = {}
    for name, model in candidates:
        model.fit(X_train, y_train)
        predicted = model.predict(X_validation)
        if isinstance(model, LinearRegressionScratch):
            predicted = np.clip(predicted, np.min(y_train), np.max(y_train))
        predictions[name] = predicted
        results.append({"Model": name, **regression_metrics(y_validation, predicted)})

    polynomial_name = "Scratch Polynomial L2"
    polynomial_regularization = 0.001
    feature_engineer = RegressionFeatureEngineer().fit(X_train, preprocessor)
    X_train_polynomial = feature_engineer.transform(X_train)
    X_validation_polynomial = feature_engineer.transform(X_validation)
    polynomial_model = LinearRegressionScratch(
        penalty="l2",
        alpha=polynomial_regularization,
        learning_rate=0.03,
        max_iter=5000,
        tol=1e-7,
        random_state=RANDOM_STATE,
    ).fit(X_train_polynomial, y_train)
    polynomial_prediction = np.clip(
        polynomial_model.predict(X_validation_polynomial),
        np.min(y_train),
        np.max(y_train),
    )
    predictions[polynomial_name] = polynomial_prediction
    results.append(
        {
            "Model": polynomial_name,
            **regression_metrics(y_validation, polynomial_prediction),
        }
    )

    ensemble_name = "Position-aware ensemble"
    ensemble = PositionAwareRegressionEnsemble().fit(fit_frame)
    ensemble_prediction = ensemble.predict(validation_frame)
    predictions[ensemble_name] = ensemble_prediction
    results.append(
        {
            "Model": ensemble_name,
            **regression_metrics(y_validation, ensemble_prediction),
        }
    )

    results_frame = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    results_frame.to_csv(
        os.path.join(output_dir, "regression_validation.csv"), index=False
    )
    print(results_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    scratch_models = {
        name: model
        for name, model in candidates
        if isinstance(model, LinearRegressionScratch)
    }
    scratch_models[polynomial_name] = polynomial_model
    scratch_results = results_frame[
        results_frame["Model"].isin(scratch_models)
    ]
    if scratch_results.empty:
        raise RuntimeError("Tidak ada kandidat Linear Regression from scratch")
    submission_model_name = scratch_results.iloc[0]["Model"]
    save_validation_plots(
        y_validation,
        predictions[submission_model_name],
        output_dir,
    )

    best_model = scratch_models[submission_model_name]

    full_preprocessor = RegressionPreprocessor().fit(train_frame)
    X_full, y_full = full_preprocessor.transform(train_frame)
    X_test, _ = full_preprocessor.transform(test_frame)
    full_feature_engineer = None
    if submission_model_name == polynomial_name:
        full_feature_engineer = RegressionFeatureEngineer().fit(
            X_full, full_preprocessor
        )
        X_full = full_feature_engineer.transform(X_full)
        X_test = full_feature_engineer.transform(X_test)
    best_model.fit(X_full, y_full)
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
