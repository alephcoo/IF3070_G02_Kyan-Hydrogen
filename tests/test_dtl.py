"""Tes DecisionTreeCART (klasifikasi). Jalankan: python tests/test_dtl.py  (atau pytest)."""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dtl import DecisionTreeCART


def _data_numerik(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (X[:, 0] + X[:, 1] ** 2 + rng.normal(scale=.5, size=n) > 1).astype(int)
    return X, y


def test_sama_dengan_sklearn_tanpa_nan():
    X, y = _data_numerik()
    for d in [2, 4, 6, None]:
        o = DecisionTreeCART(max_depth=d, min_samples_leaf=3).fit(X, y)
        s = DecisionTreeClassifier(criterion="gini", max_depth=d, min_samples_leaf=3, random_state=0).fit(X, y)
        if d is not None and d <= 4:      # tree dangkal: identik
            assert o.get_n_leaves() == s.get_n_leaves(), d
            assert np.allclose(o.predict_proba(X), s.predict_proba(X)), d
        else:                             # tree dalam: selisih kecil karena tie-break antar split setara
            assert abs(o.get_n_leaves() - s.get_n_leaves()) <= 2, d
            assert (o.predict(X) == s.predict(X)).mean() >= 0.98, d
    for a in [0.001, 0.01]:
        o = DecisionTreeCART(ccp_alpha=a).fit(X, y)
        s = DecisionTreeClassifier(criterion="gini", ccp_alpha=a, random_state=0).fit(X, y)
        assert abs(o.get_n_leaves() - s.get_n_leaves()) <= 2, a   # selisih kecil: tie-break


def test_numerik_kategorikal_dan_nan():
    rng = np.random.default_rng(1)
    n = 600
    a = rng.normal(size=n); b = rng.choice(["x", "y", "z"], n)
    y = ((a > 0.3) ^ (b == "y")).astype(int)
    a[rng.random(n) < .1] = np.nan
    b = b.astype(object); b[rng.random(n) < .1] = None
    df = pd.DataFrame({"a": a, "b": b})
    m = DecisionTreeCART(max_depth=4, min_samples_leaf=5).fit(df, y)
    assert (m.predict(df) == y).mean() > 0.85
    p = m.predict_proba(df)
    assert p.shape == (n, 2) and np.allclose(p.sum(1), 1)


def test_save_load():
    X, y = _data_numerik()
    X[::7, 0] = np.nan
    m = DecisionTreeCART(max_depth=5, min_samples_leaf=3).fit(pd.DataFrame(X, columns=list("abcdef")), y)
    df = pd.DataFrame(X, columns=list("abcdef"))
    with tempfile.TemporaryDirectory() as d:
        m.save(os.path.join(d, "m.pkl")); m.save_json(os.path.join(d, "m.json"))
        a = DecisionTreeCART.load(os.path.join(d, "m.pkl"))
        b = DecisionTreeCART.load_json(os.path.join(d, "m.json"))
    p = m.predict_proba(df)
    assert np.allclose(p, a.predict_proba(df)) and np.allclose(p, b.predict_proba(df))


if __name__ == "__main__":
    test_sama_dengan_sklearn_tanpa_nan(); test_numerik_kategorikal_dan_nan(); test_save_load()
    print("OK: semua tes DTL klasifikasi lolos")
