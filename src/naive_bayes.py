"""Implementasi Naive Bayes kategorikal dari frekuensi atribut.

Alur kelas ini mengikuti materi Naive Bayes: hitung prior kelas P(C), hitung
probabilitas bersyarat P(X_i | C) dari frekuensi training, lalu pilih kelas
dengan skor P(C) * produk P(X_i | C) terbesar. Setiap kolom X di sini harus
sudah berbentuk kategori; pengubahan fitur numerik kontinu menjadi kategori
dikerjakan oleh preprocessing, bukan oleh class ini.
"""

import numpy as np

from .base import BaseModel


class NaiveBayes(BaseModel):
    """Classifier kategorikal yang menyimpan tabel frekuensi probabilitas.

    ``fit`` membangun prior kelas dan satu tabel ``nilai atribut -> peluang``
    untuk setiap kombinasi kelas/kolom. ``predict_proba`` mengembalikan skor
    gabungan yang belum dinormalisasi (jumlah skor antarkelas belum tentu 1).
    Model ini tidak memakai Laplace smoothing: nilai kategori yang tidak
    terlihat pada suatu kelas saat training memiliki peluang nol.
    """

    def __init__(self, random_state=42):
        super().__init__(random_state=random_state)
        # Parameter yang dipelajari saat fit; setiap kelas memiliki prior dan
        # tabel probabilitas sendiri untuk setiap atribut.
        self.classes_ = None
        self.class_probabilities_ = None
        self.attribute_probabilities_ = None

    def fit(self, X, y):
        # X berbentuk (jumlah_baris, jumlah_fitur), y berbentuk (jumlah_baris,).
        # dtype object mengizinkan fitur kategori berupa string atau angka.
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] == 0 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X harus berupa matriks atribut dan y harus berisi satu kelas per baris")
        if any(value is None for value in X.flat) or any(value is None for value in y):
            raise ValueError("Nilai atribut dan kelas tidak boleh None")

        # Daftar kelas unik dan frekuensinya. Prior P(C) adalah frekuensi kelas
        # dibagi jumlah baris training, sesuai estimasi maksimum-likelihood.
        self.classes_, class_counts = np.unique(y, return_counts=True)
        self.class_probabilities_ = class_counts / len(y)
        self.attribute_probabilities_ = []
        for class_value in self.classes_:
            # Batasi data pada satu kelas, kemudian hitung P(X_i=value | C).
            # Penyebutnya adalah banyaknya baris pada kelas tersebut.
            class_rows = X[y == class_value]
            per_attribute = []
            for column in range(X.shape[1]):
                values, counts = np.unique(class_rows[:, column], return_counts=True)
                # Simpan peluang tiap kategori sebagai dictionary. Karena tidak
                # ada smoothing, kategori yang tidak tercatat nanti bernilai 0.
                per_attribute.append(dict(zip(values.tolist(), (counts / len(class_rows)).tolist())))
            self.attribute_probabilities_.append(per_attribute)
        # Dipakai untuk menolak input prediksi dengan jumlah kolom yang berbeda.
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        if self.classes_ is None:
            raise RuntimeError("Fit model Naive Bayes sebelum melakukan prediksi")
        X = np.asarray(X, dtype=object)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X harus memiliki jumlah atribut yang sama dengan data train")
        scores = np.empty((len(X), len(self.classes_)), dtype=float)
        for row_index, row in enumerate(X):
            for class_index in range(len(self.classes_)):
                # Mulai dari prior P(C), lalu kalikan P(X_i | C) untuk semua
                # fitur. Ini memakai asumsi Naive Bayes bahwa fitur independen
                # secara kondisional setelah kelas diketahui.
                score = self.class_probabilities_[class_index]
                for column, value in enumerate(row):
                    # get(..., 0) menangani kategori baru/tidak dikenal dengan
                    # peluang nol, sesuai model tanpa smoothing ini.
                    score *= self.attribute_probabilities_[class_index][column].get(value, 0.0)
                scores[row_index, class_index] = score
        return scores

    def predict(self, X):
        # argmax memilih indeks kelas dengan skor terbesar pada setiap baris.
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def verifikasi_contoh_slide22():
    """Hitung ulang query dan probabilitas yang dicantumkan di slide 22."""
    # Contoh Play Tennis di slide: untuk tiap kelas, kalikan prior kelas dengan
    # peluang empat atribut query. Pilih kelas dengan skor gabungan terbesar.
    score_yes = (9 / 14) * (2 / 9) * (3 / 9) * (3 / 9) * (3 / 9)
    score_no = (5 / 14) * (3 / 5) * (1 / 5) * (4 / 5) * (3 / 5)
    return {"yes": score_yes, "no": score_no, "prediksi": "yes" if score_yes > score_no else "no"}
