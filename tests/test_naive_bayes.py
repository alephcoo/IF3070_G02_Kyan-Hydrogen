"""Unit test untuk NaiveBayes & PCAScratch from scratch."""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.naive_bayes import NaiveBayes, PCAScratch


def test_gaussian_matches_sklearn():
    # Pastikan implementasi Gaussian murni cocok dengan GaussianNB scikit-learn
    # untuk beberapa tingkat smoothing, baik probabilitas maupun kelas prediksi.
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 12))
    y = ((X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.5, size=500)) > 0).astype(int)

    for vs in (1e-9, 1e-4, 1e-1):
        ours = NaiveBayes(var_smoothing=vs).fit(X, y)
        sk = GaussianNB(var_smoothing=vs).fit(X, y)
        diff = np.max(np.abs(ours.predict_proba(X) - sk.predict_proba(X)))
        assert diff < 1e-10, f"Selisih probabilitas terlalu besar: {diff}"
        assert np.array_equal(ours.predict(X), sk.predict(X))


def test_mixed_numeric_categorical_and_missing():
    # Uji satu dataset campuran: fitur numerik, kategori, dan nilai yang hilang.
    rng = np.random.default_rng(7)
    n = 300
    num1 = rng.normal(loc=1.0, scale=2.0, size=n)
    num2 = rng.exponential(scale=1.5, size=n)
    cat1 = rng.choice(["http", "https", "ftp"], size=n)
    cat2 = rng.choice(["id", "com", "xyz"], size=n)
    y = ((num1 > 1.0) | (cat2 == "xyz")).astype(int)

    num1[rng.random(n) < 0.08] = np.nan
    cat1_obj = cat1.astype(object)
    cat1_obj[rng.random(n) < 0.08] = None

    df_train = pd.DataFrame({"num1": num1, "num2": num2, "proto": cat1_obj, "tld": cat2})
    model = NaiveBayes(alpha=1.0).fit(df_train, y)
    assert model.cat_indices_ == [2, 3]
    assert model.num_indices_ == [0, 1]

    # Pastikan kategori yang belum pernah muncul dan NaN saat inferensi tetap
    # menghasilkan probabilitas valid yang ternormalisasi untuk setiap baris.
    df_test = df_train.iloc[:10].copy()
    df_test.loc[df_test.index[0], "tld"] = "unseen_tld"
    df_test.loc[df_test.index[1], "num2"] = np.nan
    proba = model.predict_proba(df_test)
    assert proba.shape == (10, 2)
    assert np.all(np.isfinite(proba))
    assert np.allclose(proba.sum(axis=1), 1.0)

    # Pastikan serialisasi lalu pemuatan ulang mempertahankan hasil model.
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "nb.pkl")
        model.save(p)
        loaded = NaiveBayes.load(p)
    assert np.allclose(proba, loaded.predict_proba(df_test))
    assert np.array_equal(model.predict(df_test), loaded.predict(df_test))


def test_pca_scratch_matches_sklearn():
    # Bandingkan jumlah komponen dan varians PCA dengan scikit-learn.
    rng = np.random.default_rng(123)
    X = rng.normal(size=(200, 15))
    ours = PCAScratch(n_components=0.90).fit(X)
    sk = PCA(n_components=0.90).fit(X)
    assert ours.n_components_ == sk.n_components_
    assert np.allclose(ours.explained_variance_ratio_, sk.explained_variance_ratio_)
    # Arah komponen PCA boleh terbalik tandanya; karena itu bandingkan magnitudo.
    Z_ours = ours.transform(X)
    Z_sk = sk.transform(X)
    assert np.allclose(np.abs(Z_ours), np.abs(Z_sk))


if __name__ == "__main__":
    # Jalankan semua pemeriksaan ini saat file dieksekusi langsung.
    test_gaussian_matches_sklearn()
    test_mixed_numeric_categorical_and_missing()
    test_pca_scratch_matches_sklearn()
    print("OK: seluruh unit test NaiveBayes & PCAScratch lolos")
