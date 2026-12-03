"""Tes NaiveBayes berdasarkan contoh dan rumus pada slide IF3070."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.naive_bayes import NaiveBayes


def play_tennis_data():
    rows = [
        ["sunny", "hot", "high", "false"],
        ["sunny", "hot", "high", "true"],
        ["overcast", "hot", "high", "false"],
        ["rainy", "mild", "high", "false"],
        ["rainy", "cool", "normal", "false"],
        ["rainy", "cool", "normal", "true"],
        ["overcast", "cool", "normal", "true"],
        ["sunny", "mild", "high", "false"],
        ["sunny", "cool", "normal", "false"],
        ["rainy", "mild", "normal", "false"],
        ["sunny", "mild", "normal", "true"],
        ["overcast", "mild", "high", "true"],
        ["overcast", "hot", "normal", "false"],
        ["rainy", "mild", "high", "true"],
    ]
    labels = np.array([
        "no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes",
        "yes", "yes", "yes", "no",
    ])
    # Kategori pada contoh slide dikodekan ke bilangan agar sesuai kontrak model.
    maps = [
        {"sunny": 0, "overcast": 1, "rainy": 2},
        {"hot": 0, "mild": 1, "cool": 2},
        {"high": 0, "normal": 1},
        {"false": 0, "true": 1},
    ]
    X = np.array([[maps[j][value] for j, value in enumerate(row)] for row in rows])
    query = np.array([[maps[0]["sunny"], maps[1]["cool"], maps[2]["high"], maps[3]["true"]]])
    return X, labels, query


def test_play_tennis_scores_and_prediction():
    X, y, query = play_tennis_data()
    model = NaiveBayes().fit(X, y)
    scores = model._scores(query)[0]
    no_idx = np.flatnonzero(model.classes_ == "no")[0]
    yes_idx = np.flatnonzero(model.classes_ == "yes")[0]
    assert np.isclose(scores[yes_idx], 9 / 14 * 2 / 9 * 3 / 9 * 3 / 9 * 3 / 9)
    assert np.isclose(scores[no_idx], 5 / 14 * 3 / 5 * 1 / 5 * 4 / 5 * 3 / 5)
    assert np.isclose(scores[yes_idx], 0.0053, atol=5e-5)
    assert np.isclose(scores[no_idx], 0.0206, atol=5e-5)
    assert model.predict(query)[0] == "no"


def test_unseen_category_has_zero_scores_and_proba():
    X = np.array([[0, 1], [0, 2], [1, 1], [1, 2]])
    y = np.array([0, 0, 1, 1])
    model = NaiveBayes().fit(X, y)
    scores = model._scores(np.array([[9, 1]]))
    probabilities = model.predict_proba(np.array([[9, 1]]))
    assert np.array_equal(scores, np.zeros((1, 2)))
    assert np.array_equal(probabilities, np.zeros((1, 2)))
    assert model.predict(np.array([[9, 1]])).item() == 0


def test_predict_proba_sums_to_one_for_nonzero_rows():
    X, y, query = play_tennis_data()
    model = NaiveBayes().fit(X, y)
    probabilities = model.predict_proba(np.vstack([query, X[:3]]))
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_save_load_and_repeatability():
    X, y, query = play_tennis_data()
    model = NaiveBayes(random_state=7).fit(X, y)
    expected = model.predict_proba(query)
    assert np.array_equal(expected, model.predict_proba(query))
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "naive_bayes.pkl")
        model.save(path)
        restored = NaiveBayes.load(path)
    assert restored.random_state == 7
    assert np.array_equal(model.predict(query), restored.predict(query))
    assert np.array_equal(expected, restored.predict_proba(query))


def test_nan_input_is_rejected():
    try:
        NaiveBayes().fit(np.array([[0.0], [np.nan]]), np.array([0, 1]))
    except ValueError as exc:
        assert "NaN" in str(exc)
    else:
        raise AssertionError("NaiveBayes must reject NaN inputs")


if __name__ == "__main__":
    test_play_tennis_scores_and_prediction()
    test_unseen_category_has_zero_scores_and_proba()
    test_predict_proba_sums_to_one_for_nonzero_rows()
    test_save_load_and_repeatability()
    test_nan_input_is_rejected()
    print("OK: semua tes NaiveBayes lolos")
