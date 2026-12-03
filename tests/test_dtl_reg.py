"""Tes DecisionTreeRegressorCART dan PreprocessorDTLReg. Jalankan: python tests/test_dtl_reg.py"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dtl_reg import DecisionTreeRegressorCART
from src.prep_dtl import OrdinalMapper, PreprocessorDTLReg, split_data_reg


def _numerik(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = 3 * X[:, 0] + X[:, 1] ** 2 + rng.normal(scale=.5, size=n)
    return X, y


def test_sama_dengan_sklearn_tanpa_nan():
    X, y = _numerik()
    for d in [2, 4, 6, None]:
        o = DecisionTreeRegressorCART(max_depth=d, min_samples_leaf=3).fit(X, y)
        s = DecisionTreeRegressor(max_depth=d, min_samples_leaf=3, random_state=0).fit(X, y)
        assert o.get_n_leaves() == s.get_n_leaves(), d
        assert np.allclose(o.predict(X), s.predict(X)), d
    r = y.var()
    for a in [1e-3 * r, 1e-2 * r]:
        o = DecisionTreeRegressorCART(ccp_alpha=a).fit(X, y)
        s = DecisionTreeRegressor(ccp_alpha=a, random_state=0).fit(X, y)
        assert o.get_n_leaves() == s.get_n_leaves(), a
        assert np.allclose(o.predict(X), s.predict(X)), a
    o = DecisionTreeRegressorCART(max_depth=5).fit(X, y)
    s = DecisionTreeRegressor(max_depth=5, random_state=0).fit(X, y)
    # importance hampir sama (selisih kecil hanya bila dua fitur memberi partisi yang sama persis)
    assert np.allclose(o.feature_importances_, s.feature_importances_, atol=1e-2)


def test_kategorikal_dan_nan():
    rng = np.random.default_rng(2)
    n = 900
    pos = rng.choice(["GK", "DF", "MF", "FW"], n)
    a = rng.normal(size=n)
    y = 60 + 10 * (pos == "GK") + 5 * (pos == "FW") + 4 * a + rng.normal(scale=.5, size=n)
    gk = np.where(pos == "GK", rng.normal(70, 5, n), np.nan)     # NaN struktural
    df = pd.DataFrame({"pos": pos.astype(object), "a": a, "gk": gk})
    m = DecisionTreeRegressorCART(max_depth=6, min_samples_leaf=5).fit(df, y)
    rmse = np.sqrt(np.mean((m.predict(df) - y) ** 2))
    assert rmse < 0.5 * y.std(), rmse
    df2 = df.copy(); df2.loc[::5, "pos"] = None; df2.loc[::4, "a"] = np.nan
    assert np.isfinite(m.predict(df2)).all()


def test_save_load():
    X, y = _numerik()
    X[::9, 1] = np.nan
    df = pd.DataFrame(X, columns=list("abcdef"))
    m = DecisionTreeRegressorCART(max_depth=6, min_samples_leaf=3).fit(df, y)
    with tempfile.TemporaryDirectory() as d:
        m.save(os.path.join(d, "m.pkl")); m.save_json(os.path.join(d, "m.json"))
        a = DecisionTreeRegressorCART.load(os.path.join(d, "m.pkl"))
        b = DecisionTreeRegressorCART.load_json(os.path.join(d, "m.json"))
    p = m.predict(df)
    assert np.allclose(p, a.predict(df)) and np.allclose(p, b.predict(df))


def test_preprocessor():
    rng = np.random.default_rng(3)
    n = 500
    df = pd.DataFrame({
        "id": [f"{i:06d}" for i in range(n)],
        "nama": [f"pemain_{i}" for i in range(n)],                       # unik -> dibuang
        "konstan": 1.0,
        "tinggi": [f"{v}cm" for v in rng.integers(160, 200, n)],         # teks berisi angka
        "kaki": rng.choice(["kiri", "kanan"], n),
        "liga": rng.choice([f"L{i}" for i in range(40)], n),             # >30 kategori -> __lain__
        "umur": rng.integers(17, 40, n).astype(float),
        "target": rng.normal(70, 7, n)})
    df.loc[::10, "umur"] = np.nan
    tr, va = split_data_reg(df, val_size=0.2)
    assert len(tr) + len(va) == n
    p = PreprocessorDTLReg().fit(tr)
    assert "nama" in p.dropped_ and "konstan" in p.dropped_
    assert "tinggi" in p.num_cols_ and "kaki" in p.cat_levels_
    Xt, yt = p.transform(tr)
    df_baru = va.copy(); df_baru.loc[df_baru.index[0], "kaki"] = "kategori_baru"; df_baru["target"] = np.nan
    Xv, yv = p.transform(df_baru)
    assert list(Xt.columns) == list(Xv.columns) and Xv["kaki"].iloc[0] == "__lain__"
    assert Xt["tinggi"].between(160, 200).all()
    assert Xt["liga"].nunique() <= 31
    om = OrdinalMapper().fit(Xt)
    assert om.transform(Xv).select_dtypes(exclude="number").shape[1] == 0


if __name__ == "__main__":
    test_sama_dengan_sklearn_tanpa_nan(); test_kategorikal_dan_nan(); test_save_load(); test_preprocessor()
    print("OK: semua tes DTL regresi lolos")
