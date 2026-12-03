"""Evaluate phishing KNN and build a competition CSV from the same pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier

from .knn import KNN
from .preprocessing import (
    ID_COL,
    Preprocessor,
    classification_data_dir,
    drop_duplicates_train,
    load_data,
    prepare,
)
from .submission import check_against_sample, make_submission


PROJECT_DIR = Path(__file__).resolve().parents[1]
K_VALUES = (3, 5, 11, 21, 31)


def evaluate(X_train, y_train, X_val, y_val, *, validation_predictions=None):
    """Compute validation metrics and optionally retain predictions for plotting."""
    rows = []
    for k in K_VALUES:
        models = {
            "NumPy": KNN(n_neighbors=k),
            "scikit-learn": KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="uniform"),
        }
        for name, model in models.items():
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X_val)
            predicted = model.classes_[probabilities.argmax(axis=1)]
            positive_column = np.flatnonzero(model.classes_ == 1).item()
            positive_scores = probabilities[:, positive_column]
            if validation_predictions is not None:
                validation_predictions[name, k] = (positive_scores, predicted)
            rows.append({
                "model": name,
                "k": k,
                "roc_auc": roc_auc_score(y_val, positive_scores),
                "f1": f1_score(y_val, predicted),
            })
    return pd.DataFrame(rows)


def save_plot(results, filepath):
    figure = Figure(figsize=(9, 3.6), layout="constrained")
    axes = figure.subplots(1, 2)
    styles = {
        "NumPy": {"linestyle": "-", "marker": "o"},
        "scikit-learn": {"linestyle": "--", "marker": "s", "markerfacecolor": "none"},
    }
    for axis, metric, title in zip(axes, ("roc_auc", "f1"), ("ROC AUC", "F1 kelas positif")):
        for model, group in results.groupby("model", sort=False):
            axis.plot(group["k"], group[metric], label=model, **styles[model])
        axis.set(xlabel="Jumlah tetangga (k)", title=title, xticks=K_VALUES)
        axis.grid(alpha=0.3)
    axes[0].legend()
    figure.savefig(filepath, dpi=160)


def save_diagnostic_plot(y_val, validation_predictions, k, filepath):
    figure = Figure(figsize=(9, 3.1), layout="constrained")
    roc, matrix_plot = figure.subplots(1, 2)
    styles = (
        ("NumPy", "#006283", 2.8, "-"),
        ("scikit-learn", "#D17738", 1.3, "--"),
    )
    matrices = {}
    for name, color, linewidth, linestyle in styles:
        scores, predicted = validation_predictions[name, k]
        fpr, tpr, _ = roc_curve(y_val, scores)
        roc.plot(fpr, tpr, color=color, linewidth=linewidth, linestyle=linestyle, label=f"KNN {name}")
        matrices[name] = confusion_matrix(y_val, predicted, labels=[0, 1])

    roc.plot([0, 1], [0, 1], color="#969ca4", linestyle=":", linewidth=1)
    roc.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"Kurva ROC pada k = {k}",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    roc.legend(loc="lower right", fontsize=8)
    roc.grid(alpha=0.18)

    matrix = matrices["NumPy"]
    title = f"Matriks kebingungan pada k = {k}"
    if not np.array_equal(matrix, matrices["scikit-learn"]):
        title = f"Matriks kebingungan KNN NumPy pada k = {k}"
    matrix_plot.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for (row, column), count in np.ndenumerate(matrix):
        color = "white" if count > matrix.max() / 2 else "#1a2736"
        matrix_plot.text(column, row, str(count), ha="center", va="center", fontsize=13, color=color)
    matrix_plot.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["0", "1"],
        yticklabels=["0", "1"],
        xlabel="Kelas prediksi",
        ylabel="Kelas aktual",
        title=title,
    )
    figure.savefig(filepath, dpi=210)


def run():
    data_dir = classification_data_dir(PROJECT_DIR)
    output_dir = PROJECT_DIR / "output"
    train_path, test_path = data_dir / "train.csv", data_dir / "test.csv"
    sample_path = data_dir / "sample_submission.csv"
    X_train, y_train, X_val, y_val, *_ = prepare(train_path, test_path)
    validation_predictions = {}
    results = evaluate(X_train, y_train, X_val, y_val, validation_predictions=validation_predictions)
    scratch = results.loc[results["model"] == "NumPy"]
    best = scratch.sort_values(["roc_auc", "k"], ascending=[False, True]).iloc[0]
    best_k = int(best["k"])

    # Refit with all labeled data once the validation experiment selects k.
    train, test = load_data(train_path, test_path)
    train = drop_duplicates_train(train)
    preprocessor = Preprocessor().fit(train)
    X_full, y_full = preprocessor.transform(train)
    X_test, _ = preprocessor.transform(test)
    model = KNN(n_neighbors=best_k).fit(X_full, y_full)

    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = output_dir / "submission_knn.csv"
    submission = make_submission(model, X_test, test[ID_COL].to_numpy(), path=candidate_path)
    check_against_sample(submission, sample_path=sample_path)
    results.to_csv(output_dir / "knn_validation.csv", index=False)
    save_plot(results, output_dir / "knn_validation.png")
    save_diagnostic_plot(y_val, validation_predictions, best_k, output_dir / "roc_confusion.png")

    print(results.to_string(index=False, float_format="{:.6f}".format))
    print(f"\nKNN NumPy terpilih: k={best_k}, ROC AUC validasi={best['roc_auc']:.6f}")
    print(f"CSV kandidat: {candidate_path.relative_to(PROJECT_DIR)} ({len(submission)} baris)")
    return results


if __name__ == "__main__":
    run()
