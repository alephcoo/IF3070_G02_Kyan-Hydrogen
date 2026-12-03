"""Preprocessing khusus DTL: sama seperti Preprocessor di preprocessing.py,
tapi NaN DIBIARKAN (tanpa imputasi) dan tanpa standardisasi/log, karena tree
menangani missing value sendiri dan tidak peduli skala fitur."""
import numpy as np
import pandas as pd

try:
    from .preprocessing import (Preprocessor, load_data, split_data,
                                drop_duplicates_train, ID_COL, TARGET_COL)
except ImportError:
    from preprocessing import (Preprocessor, load_data, split_data,
                               drop_duplicates_train, ID_COL, TARGET_COL)


class PreprocessorDTL(Preprocessor):
    def __init__(self, **kw):
        super().__init__(scale=False, log_skewed=False, **kw)

    def fit(self, train_df):
        X = self._features(train_df)
        # nilai negatif di train dianggap sentinel (mis. -1 = WHOIS kosong)
        self.sentinel_cols_ = [c for c in X.columns if (X[c] < 0).any()]
        self.features_ = list(self._clean(X).columns)
        return self

    def transform(self, df):
        X = self._clean(self._features(df))[self.features_]
        y = df[self.target].to_numpy() if self.target in df.columns else None
        return X, y  # X tetap DataFrame (ada NaN), nama kolom terjaga


def prepare_dtl(train_path="data/train.csv", test_path="data/test.csv", val_size=0.2):
    full, test = load_data(train_path, test_path)
    train_df, val_df = split_data(full, val_size=val_size)
    train_df = drop_duplicates_train(train_df)
    prep = PreprocessorDTL().fit(train_df)
    X_train, y_train = prep.transform(train_df)
    X_val, y_val = prep.transform(val_df)
    X_test, _ = prep.transform(test)
    return X_train, y_train, X_val, y_val, X_test, test[ID_COL].to_numpy(), prep
