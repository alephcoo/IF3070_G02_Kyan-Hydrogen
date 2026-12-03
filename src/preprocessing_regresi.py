"""Preprocessing dataset Regresi Rating Pemain (Tubes 2 IF3070).

Semua statistik (median, modus, kategori one-hot, mean, std) dihitung HANYA dari train.
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pathlib import Path

TARGET_COL = "target"
ID_COL = "id"
RANDOM_STATE = 42


def regression_data_dir(project_dir="."):
    """Cari folder data regresi (mendukung data/regresi, data/regression, atau data)."""
    root = Path(project_dir)
    req = ("train.csv", "test.csv", "sample_submission.csv")
    for cand in (root / "data" / "regresi", root / "data" / "regression", root / "data"):
        if all((cand / f).is_file() for f in req):
            cols = pd.read_csv(cand / "train.csv", nrows=1).columns
            if "potensi" in cols:
                return cand
    raise FileNotFoundError(
        f"Letakkan {', '.join(req)} dari Kaggle Regresi di {root / 'data' / 'regresi'}."
    )


def load_data(train_path="data/regresi/train.csv", test_path="data/regresi/test.csv"):
    return pd.read_csv(train_path), pd.read_csv(test_path)


def split_data(df, val_size=0.2, random_state=RANDOM_STATE):
    train_df, val_df = train_test_split(df, test_size=val_size, random_state=random_state)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


class RegPreprocessor:
    """Imputasi (median numerik, modus kategorikal) + one-hot + standardisasi (fit di train)."""

    LOG_COLS = ("nilai_pasar", "gaji", "klausul_pelepasan")  # sangat condong ke kanan

    def __init__(self, target=TARGET_COL, drop_cols=(ID_COL,), scale=True, log_money=True):
        self.target = target
        self.drop_cols = list(drop_cols)
        self.scale = scale
        self.log_money = log_money

    def _features(self, df):
        return df.drop(columns=[c for c in self.drop_cols + [self.target] if c in df.columns])

    def _log(self, X):
        X = X.copy()
        if self.log_money:
            for c in self.LOG_COLS:
                if c in X.columns:
                    X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def fit(self, train_df):
        X = self._log(self._features(train_df))
        self.num_cols_ = list(X.select_dtypes("number").columns)
        self.cat_cols_ = list(X.select_dtypes(exclude="number").columns)
        self.medians_ = X[self.num_cols_].median()
        self.modes_ = {c: X[c].mode().iloc[0] for c in self.cat_cols_}
        self.categories_ = {c: sorted(X[c].fillna(self.modes_[c]).unique()) for c in self.cat_cols_}
        Z = self._encode(X)
        self.columns_ = list(Z.columns)
        self.mean_ = Z.mean()
        self.std_ = Z.std(ddof=0).replace(0, 1.0)
        return self

    def _encode(self, X):
        Z = X[self.num_cols_].fillna(self.medians_).copy()
        for c in self.cat_cols_:
            v = X[c].fillna(self.modes_[c])
            for cat in self.categories_[c]:
                Z[f"{c}={cat}"] = (v == cat).astype(float)
        return Z

    def transform(self, df):
        Z = self._encode(self._log(self._features(df)))
        Z = Z.reindex(columns=self.columns_, fill_value=0.0)
        if self.scale:
            Z = (Z - self.mean_) / self.std_
        y = df[self.target].to_numpy(dtype=float) if self.target in df.columns else None
        return Z.to_numpy(dtype=float), y

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)


def prepare(train_path="data/regresi/train.csv", test_path="data/regresi/test.csv", val_size=0.2):
    """-> X_train, y_train, X_val, y_val, X_test, test_ids, prep"""
    full, test = load_data(train_path, test_path)
    train_df, val_df = split_data(full, val_size=val_size)
    prep = RegPreprocessor().fit(train_df)
    X_train, y_train = prep.transform(train_df)
    X_val, y_val = prep.transform(val_df)
    X_test, _ = prep.transform(test)
    return X_train, y_train, X_val, y_val, X_test, test[ID_COL].to_numpy(), prep


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}
