"""Pembuat file submission Kaggle (klasifikasi): kolom `id,target`."""
import os

import numpy as np
import pandas as pd


def make_submission(model, X_test, ids, path="output/submission.csv", proba=True):
    """Tulis submission Kaggle klasifikasi.

    Metrik Kaggle = ROC AUC, jadi `target` harus probabilitas kelas 1 (0..1),
    BUKAN label 0/1. Default proba=True (model.predict_proba).
    proba=False hanya untuk debugging (label 0/1 membuat AUC buruk).
    """
    if proba:
        p = np.asarray(model.predict_proba(X_test))
        pred = p[:, 1] if p.ndim == 2 else p
    else:
        pred = np.asarray(model.predict(X_test)).astype(int)
    sub = pd.DataFrame({"id": ids, "target": pred})
    assert len(sub) == len(ids) and sub["id"].is_unique
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sub.to_csv(path, index=False)
    return sub


def check_against_sample(sub, sample_path="data/sample_submission.csv"):
    """Pastikan id dan urutan sama dengan sample_submission dari Kaggle."""
    sample = pd.read_csv(sample_path)
    assert list(sub.columns) == list(sample.columns), (list(sub.columns), list(sample.columns))
    assert len(sub) == len(sample)
    assert (sub["id"].to_numpy() == sample["id"].to_numpy()).all(), "urutan/id tidak sama dengan sample"
    return True


def make_submission_regresi(model, X_test, ids, path="output/submission_regresi.csv"):
    """Submission Kaggle regresi: `id,target` dengan target = prediksi rating (float)."""
    pred = np.asarray(model.predict(X_test), dtype=float)
    sub = pd.DataFrame({"id": ids, "target": pred})
    assert len(sub) == len(ids) and sub["id"].is_unique and np.isfinite(pred).all()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sub.to_csv(path, index=False)
    return sub
