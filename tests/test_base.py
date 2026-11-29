"""Tes dasar BaseModel: kontrak method dan save/load. Jalankan: python tests/test_base.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.base import BaseModel


class MajorityModel(BaseModel):
    def fit(self, X, y):
        vals, counts = np.unique(y, return_counts=True)
        self.majority_ = vals[counts.argmax()]
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_)


def test_not_implemented():
    m = BaseModel()
    for fn in (m.fit, ):
        try:
            fn(None, None)
            raise AssertionError("fit harus NotImplementedError")
        except NotImplementedError:
            pass
    for fn in (m.predict, m.predict_proba):
        try:
            fn(None)
            raise AssertionError("harus NotImplementedError")
        except NotImplementedError:
            pass


def test_save_load_roundtrip():
    X = np.zeros((5, 2))
    y = np.array([1, 1, 1, 0, 0])
    m = MajorityModel(random_state=7).fit(X, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.pkl")
        m.save(path)
        m2 = MajorityModel.load(path)
    assert hasattr(m2, "predict")
    assert m2.random_state == 7
    assert np.array_equal(m.predict(X), m2.predict(X))


if __name__ == "__main__":
    test_not_implemented()
    test_save_load_roundtrip()
    print("OK: semua tes lolos")
