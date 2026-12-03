"""Preprocessing dataset Klasifikasi Phishing (Tubes 2 IF3070).

Aturan utama: semua statistik (median, mean, std) dihitung HANYA dari train,
lalu diterapkan ke val/test. Data test tidak pernah dipakai untuk fit.
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COL = "target"
ID_COL = "id"
RANDOM_STATE = 42


def classification_data_dir(project_dir):
    """Use the notebook's data directory, with fallback to the older KNN layout."""
    data = project_dir / "data"
    required_files = ("train.csv", "test.csv", "sample_submission.csv")
    for candidate in (data, data / "classification"):
        if all((candidate / filename).is_file() for filename in required_files):
            return candidate
    raise FileNotFoundError(f"Letakkan {', '.join(required_files)} dari Kaggle Klasifikasi di {data}.")


def load_data(train_path="data/train.csv", test_path="data/test.csv"):
    return pd.read_csv(train_path), pd.read_csv(test_path)


def split_data(df, target=TARGET_COL, val_size=0.2, random_state=RANDOM_STATE):
    """Pisahkan train/val paling awal, sebelum menyentuh data apa pun."""
    train_df, val_df = train_test_split(
        df, test_size=val_size, stratify=df[target], random_state=random_state
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


class Preprocessor:
    """Sentinel negatif -> NaN (+ indikator), log1p kolom skew, imputasi median,
    standardisasi. Semua parameter di-fit hanya pada train."""

    SKEW_THRESHOLD = 5.0

    def __init__(self, target=TARGET_COL, drop_cols=(ID_COL,), scale=True, log_skewed=True):
        self.target = target
        self.drop_cols = list(drop_cols)
        self.scale = scale
        self.log_skewed = log_skewed
        self.features_ = None
        self.sentinel_cols_ = []
        self.log_cols_ = []
        self.medians_ = None
        self.mean_ = None
        self.std_ = None

    def _features(self, df):
        return df.drop(columns=[c for c in self.drop_cols + [self.target] if c in df.columns])

    def _clean(self, X):
        X = X.copy()
        for c in self.sentinel_cols_:
            X[c + "_missing"] = ((X[c] < 0) | X[c].isna()).astype(float)
            X.loc[X[c] < 0, c] = np.nan
        for c in self.log_cols_:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def fit(self, train_df):
        X = self._features(train_df)
        # kolom bernilai negatif di train dianggap sentinel (mis. -1 = WHOIS kosong)
        self.sentinel_cols_ = [c for c in X.columns if (X[c] < 0).any()]
        if self.log_skewed:
            Xs = X.copy()
            for c in self.sentinel_cols_:
                Xs.loc[Xs[c] < 0, c] = np.nan
            nonneg = [c for c in Xs.columns if (Xs[c].dropna() >= 0).all()]
            self.log_cols_ = [c for c in nonneg if Xs[c].skew() > self.SKEW_THRESHOLD]
        X = self._clean(X)
        self.features_ = list(X.columns)
        self.medians_ = X.median()
        X = X.fillna(self.medians_)
        self.mean_ = X.mean()
        self.std_ = X.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, df):
        X = self._clean(self._features(df))[self.features_].fillna(self.medians_)
        if self.scale:
            X = (X - self.mean_) / self.std_
        y = df[self.target].to_numpy() if self.target in df.columns else None
        return X.to_numpy(dtype=float), y

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)


def drop_duplicates_train(train_df):
    """Hapus duplikat hanya pada train (abaikan kolom id)."""
    cols = [c for c in train_df.columns if c != ID_COL]
    return train_df.drop_duplicates(subset=cols).reset_index(drop=True)


def oversample_train(X, y, random_state=RANDOM_STATE):
    """Random oversampling kelas minoritas. HANYA untuk train. Data sekarang
    seimbang (~50/50) sehingga fungsi ini opsional."""
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    n_max = counts.max()
    idx = []
    for c in classes:
        ci = np.where(y == c)[0]
        idx.append(ci)
        if len(ci) < n_max:
            idx.append(rng.choice(ci, n_max - len(ci), replace=True))
    idx = rng.permutation(np.concatenate(idx))
    return X[idx], y[idx]


def prepare(train_path="data/train.csv", test_path="data/test.csv", val_size=0.2):
    """Pipeline lengkap -> (X_train, y_train, X_val, y_val, X_test, test_ids, prep)."""
    full, test = load_data(train_path, test_path)
    train_df, val_df = split_data(full, val_size=val_size)
    train_df = drop_duplicates_train(train_df)
    prep = Preprocessor().fit(train_df)
    X_train, y_train = prep.transform(train_df)
    X_val, y_val = prep.transform(val_df)
    X_test, _ = prep.transform(test)
    return X_train, y_train, X_val, y_val, X_test, test[ID_COL].to_numpy(), prep
