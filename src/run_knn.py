"""Evaluate phishing KNN and build a competition CSV from the same pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from .knn import KNN
from .preprocessing import ID_COL, Preprocessor, drop_duplicates_train, load_data, prepare
from .submission import check_against_sample, make_submission


PROJECT_DIR = Path(__file__).resolve().parents[1]
K_VALUES = (3, 5, 11, 21, 31)


def evaluate(X_train, y_train, X_val, y_val):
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
            rows.append({
                "model": name,
                "k": k,
                "roc_auc": roc_auc_score(y_val, probabilities[:, positive_column]),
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


def run():
    data_dir = PROJECT_DIR / "data" / "classification"
    output_dir = PROJECT_DIR / "output"
    train_path, test_path = data_dir / "train.csv", data_dir / "test.csv"
    sample_path = data_dir / "sample_submission.csv"
    missing = [path.name for path in (train_path, test_path, sample_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"File belum ada di {data_dir}: {', '.join(missing)}")

    X_train, y_train, X_val, y_val, *_ = prepare(train_path, test_path)
    results = evaluate(X_train, y_train, X_val, y_val)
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

    print(results.to_string(index=False, float_format="{:.6f}".format))
    print(f"\nKNN NumPy terpilih: k={best_k}, ROC AUC validasi={best['roc_auc']:.6f}")
    print(f"CSV kandidat: {candidate_path.relative_to(PROJECT_DIR)} ({len(submission)} baris)")
    return results


if __name__ == "__main__":
    run()
