"""Naive Bayes kategorikal sesuai rumus frekuensi pada slide IF3070.

Masukan harus berupa atribut diskret numerik yang telah di-encode.
"""
import numpy as np

try:
    from .base import BaseModel
except ImportError:  # dijalankan sebagai skrip biasa
    from base import BaseModel


class NaiveBayes(BaseModel):
    """Naive Bayes kategorikal tanpa smoothing.

    Probabilitas kelas dan kondisional dihitung dari frekuensi data training.
    Kategori yang tidak terlihat saat training memiliki probabilitas kondisional
    nol, sesuai rumus pada slide.
    """

    def __init__(self, random_state=42):
        super().__init__(random_state)
        self.classes_ = None
        self.feature_categories_ = None
        self.class_priors_ = None
        self.conditional_probs_ = None

    @staticmethod
    def _matrix(X):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X harus berisi atribut diskret yang di-encode numerik") from exc
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X harus berupa matriks dengan setidaknya satu fitur")
        if np.isnan(X).any():
            raise ValueError("X mengandung NaN; bersihkan/imputasi data sebelum memakai NaiveBayes")
        return X

    def fit(self, X, y):
        X = self._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y harus satu label untuk setiap baris X")
        if len(y) == 0:
            raise ValueError("data training tidak boleh kosong")

        self.classes_, y_index = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        class_counts = np.bincount(y_index, minlength=n_classes)
        self.class_priors_ = class_counts / len(y)
        self.feature_categories_ = []
        self.conditional_probs_ = []

        for j in range(X.shape[1]):
            categories, x_index = np.unique(X[:, j], return_inverse=True)
            counts = np.zeros((len(categories), n_classes), dtype=float)
            np.add.at(counts, (x_index, y_index), 1)
            self.feature_categories_.append(categories)
            self.conditional_probs_.append(counts / class_counts[None, :])

        self.n_features_in_ = X.shape[1]
        return self

    def _scores(self, X):
        if self.classes_ is None:
            raise RuntimeError("Fit model NaiveBayes sebelum melakukan prediksi")
        X = self._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("jumlah fitur X berbeda dari saat fit")

        scores = np.broadcast_to(self.class_priors_, (len(X), len(self.classes_))).copy()
        for j, (categories, probabilities) in enumerate(
            zip(self.feature_categories_, self.conditional_probs_)
        ):
            matches = X[:, j, None] == categories[None, :]
            scores *= matches @ probabilities
        return scores

    def predict_proba(self, X):
        """Kembalikan skor Bayes hasil kali frekuensi yang dinormalisasi.

        Baris yang semua skornya nol dibiarkan nol, sesuai kontrak tugas.
        """
        scores = self._scores(X)
        totals = scores.sum(axis=1, keepdims=True)
        return np.divide(scores, totals, out=np.zeros_like(scores), where=totals != 0)

    def predict(self, X):
        # np.argmax deterministik memilih kelas pertama pada skor seri.
        return self.classes_[np.argmax(self._scores(X), axis=1)]
