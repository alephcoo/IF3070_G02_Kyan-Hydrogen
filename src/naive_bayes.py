"""Naive Bayes (Gaussian + Kategorikal) & PCA from scratch dengan NumPy.

Fitur NaiveBayes:
- Mewarisi BaseModel (fit, predict, predict_proba, save, load).
- Menangani fitur numerik (distribusi Gaussian per kelas dengan var_smoothing)
  dan fitur kategorikal (distribusi kategorikal per kelas dengan Laplace smoothing).
- Deteksi kolom kategorikal otomatis pada DataFrame / array bertipe objek,
  mode 'auto_binary' untuk memperlakukan fitur biner sebagai kategorikal,
  atau daftar indeks/nama kolom eksplisit melalui `categorical_features`.
- Perhitungan dilakukan di ruang log-probabilitas dengan log-sum-exp agar stabil
  secara numerik pada dimensi fitur besar.
- Nilai hilang (NaN / None) pada fitur numerik dimarginalisasi saat inferensi
  (kontribusi log-likelihood = 0), sedangkan pada fitur kategorikal dipetakan ke
  token khusus.

Hanya menggunakan NumPy dan pustaka bawaan Python.
Referensi:
- N. U. Maulidevi, Slide Kuliah IF3170/IF3070 "Bayes Net", STEI ITB.
- Dokumentasi rumusan GaussianNB & CategoricalNB (var_smoothing & Laplace smoothing).
"""
import numpy as np

try:
    from .base import BaseModel
except ImportError:
    from base import BaseModel


_MISSING_TOKEN = "__MISSING__"


def _is_missing_obj(val):
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    return False


def _logsumexp(log_probs):
    """Hitung log(sum(exp(log_probs))) per baris secara stabil."""
    # Kurangi nilai maksimum sebelum eksponensial agar angka tidak overflow.
    max_val = np.max(log_probs, axis=1, keepdims=True)
    return max_val + np.log(np.sum(np.exp(log_probs - max_val), axis=1, keepdims=True))


class NaiveBayes(BaseModel):
    """Hybrid Gaussian & Categorical Naive Bayes from scratch."""

    def __init__(
        self,
        var_smoothing=1e-9,
        alpha=1.0,
        categorical_features=None,
        priors=None,
        random_state=42,
    ):
        super().__init__(random_state=random_state)
        if var_smoothing < 0:
            raise ValueError("var_smoothing harus >= 0")
        if alpha < 0:
            raise ValueError("alpha (Laplace smoothing) harus >= 0")
        self.var_smoothing = float(var_smoothing)
        self.alpha = float(alpha)
        self.categorical_features = categorical_features
        self.priors = priors

        self.classes_ = None
        self.class_prior_ = None
        self.n_features_in_ = None
        self.feature_names_in_ = None
        self.num_indices_ = None
        self.cat_indices_ = None
        self.theta_ = None
        self.var_ = None
        self.epsilon_ = 0.0
        self.cat_log_probs_ = None
        self.cat_unseen_log_prob_ = None

    def _extract_columns(self, X, is_fit=False):
        """Ekstrak kolom mentah baik dari DataFrame maupun ndarray."""
        if hasattr(X, "dtypes") and hasattr(X, "to_numpy"):
            if is_fit:
                self.feature_names_in_ = [str(c) for c in X.columns]
            n_rows, n_cols = X.shape
            cols = [X.iloc[:, j].to_numpy() for j in range(n_cols)]
            # Pandas menyimpan jenis data tiap kolom, sehingga tipe selain angka
            # dapat dikenali sebagai kategorikal tanpa menebak isi nilainya.
            auto_cat = [
                j for j, dt in enumerate(X.dtypes) if dt.kind not in ("b", "i", "u", "f")
            ]
            return cols, n_rows, n_cols, auto_cat

        arr = np.asarray(X)
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError("X harus matriks 2 dimensi dengan minimal 1 fitur")
        n_rows, n_cols = arr.shape
        cols = [arr[:, j] for j in range(n_cols)]
        auto_cat = []
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            # Array object dapat mencampur angka dan teks; periksa setiap kolom.
            for j in range(n_cols):
                col = cols[j]
                is_cat = False
                for v in col:
                    if _is_missing_obj(v):
                        continue
                    if isinstance(v, (str, bytes)):
                        is_cat = True
                        break
                    try:
                        float(v)
                    except (TypeError, ValueError):
                        is_cat = True
                        break
                if is_cat:
                    auto_cat.append(j)
        return cols, n_rows, n_cols, auto_cat

    def _resolve_feature_types(self, cols, n_cols, auto_cat):
        spec = self.categorical_features
        if spec is None:
            # Pilihan default: gunakan hasil deteksi otomatis.
            cat_set = set(auto_cat)
        elif spec == "auto_binary":
            # Selain kolom kategorikal otomatis, 0/1 diperlakukan sebagai kategori.
            cat_set = set(auto_cat)
            for j in range(n_cols):
                if j in cat_set:
                    continue
                arr = np.asarray(cols[j], dtype=np.float64)
                valid = arr[~np.isnan(arr)]
                uniq = np.unique(valid)
                if 1 <= len(uniq) <= 2 and np.all(np.isin(uniq, [0.0, 1.0])):
                    cat_set.add(j)
        else:
            # Pengguna dapat menentukan kolom lewat nama, indeks, atau mask boolean.
            cat_set = set(auto_cat)
            name_to_idx = (
                {name: idx for idx, name in enumerate(self.feature_names_in_)}
                if self.feature_names_in_ is not None
                else {}
            )
            spec_list = list(spec)
            if len(spec_list) == n_cols and all(isinstance(x, (bool, np.bool_)) for x in spec_list):
                for j, flag in enumerate(spec_list):
                    if flag:
                        cat_set.add(j)
            else:
                for item in spec_list:
                    if isinstance(item, str):
                        if item not in name_to_idx:
                            raise ValueError(f"Nama kolom kategorikal tidak ditemukan: {item}")
                        cat_set.add(name_to_idx[item])
                    else:
                        idx = int(item)
                        if idx < 0 or idx >= n_cols:
                            raise ValueError(f"Indeks fitur kategorikal di luar batas: {idx}")
                        cat_set.add(idx)

        cat_indices = sorted(cat_set)
        num_indices = [j for j in range(n_cols) if j not in cat_set]
        return num_indices, cat_indices

    @staticmethod
    def _clean_cat_column(col):
        out = np.empty(len(col), dtype=object)
        for i, v in enumerate(col):
            out[i] = _MISSING_TOKEN if _is_missing_obj(v) else str(v)
        return out

    def fit(self, X, y):
        # Tahap training: tentukan tipe fitur, prior kelas, lalu parameter tiap fitur.
        y = np.asarray(y)
        cols, n_rows, n_cols, auto_cat = self._extract_columns(X, is_fit=True)
        if y.ndim != 1 or len(y) != n_rows or n_rows == 0:
            raise ValueError("Panjang y harus sama dengan jumlah baris X dan tidak kosong")

        self.n_features_in_ = n_cols
        self.num_indices_, self.cat_indices_ = self._resolve_feature_types(cols, n_cols, auto_cat)

        self.classes_, counts = np.unique(y, return_counts=True)
        n_classes = len(self.classes_)
        if self.priors is not None:
            # Prior adalah peluang awal tiap kelas sebelum melihat fitur.
            priors = np.asarray(self.priors, dtype=np.float64)
            if priors.shape != (n_classes,) or np.any(priors <= 0) or not np.isclose(priors.sum(), 1.0):
                raise ValueError("priors harus berjumlah 1.0 dan panjangnya sesuai jumlah kelas")
            self.class_prior_ = priors
        else:
            # Jika tidak diberikan, prior kelas dihitung dari proporsi data training.
            self.class_prior_ = counts.astype(np.float64) / n_rows

        # 1. Fitur numerik: simpan mean dan varians tiap kelas untuk distribusi Gaussian.
        if self.num_indices_:
            X_num = np.column_stack(
                [np.asarray(cols[j], dtype=np.float64) for j in self.num_indices_]
            )
            overall_var = np.nanvar(X_num, axis=0)
            overall_var = np.where(np.isfinite(overall_var), overall_var, 0.0)
            max_var = float(np.max(overall_var)) if overall_var.size else 0.0
            # epsilon mencegah varians nol, yang akan membuat log-likelihood tak terdefinisi.
            self.epsilon_ = self.var_smoothing * (max_var if max_var > 0.0 else 1.0)

            self.theta_ = np.zeros((n_classes, len(self.num_indices_)), dtype=np.float64)
            self.var_ = np.zeros((n_classes, len(self.num_indices_)), dtype=np.float64)
            global_mean = np.where(np.isfinite(np.nanmean(X_num, axis=0)), np.nanmean(X_num, axis=0), 0.0)

            for idx_c, c in enumerate(self.classes_):
                Xc = X_num[y == c]
                # NaN diabaikan saat menghitung statistik; jika seluruh kolom kosong,
                # gunakan mean global dan varians nol sebelum menambahkan epsilon.
                mean_c = np.nanmean(Xc, axis=0)
                var_c = np.nanvar(Xc, axis=0)
                mean_c = np.where(np.isfinite(mean_c), mean_c, global_mean)
                var_c = np.where(np.isfinite(var_c), var_c, 0.0)
                self.theta_[idx_c] = mean_c
                self.var_[idx_c] = var_c + self.epsilon_
        else:
            self.theta_ = np.empty((n_classes, 0), dtype=np.float64)
            self.var_ = np.empty((n_classes, 0), dtype=np.float64)

        # 2. Fitur kategorikal: hitung P(kategori | kelas) dengan Laplace smoothing.
        self.cat_log_probs_ = []
        self.cat_unseen_log_prob_ = []
        for j in self.cat_indices_:
            col_clean = self._clean_cat_column(cols[j])
            categories = sorted(set(col_clean.tolist()))
            k_cat = len(categories)
            table = {}
            unseen = np.zeros(n_classes, dtype=np.float64)
            for idx_c, c in enumerate(self.classes_):
                sub = col_clean[y == c]
                n_c = len(sub)
                # Penyebut normalisasi untuk kategori yang terlihat saat training.
                denom = n_c + self.alpha * k_cat
                unseen_denom = n_c + self.alpha * (k_cat + 1)
                # Simpan peluang untuk kategori baru agar prediksi tetap terdefinisi.
                unseen[idx_c] = np.log(max(self.alpha, 1e-15) / max(unseen_denom, 1e-15))
                vals, cnts = np.unique(sub, return_counts=True)
                cnt_map = dict(zip(vals.tolist(), cnts.tolist()))
                for cat in categories:
                    prob = (cnt_map.get(cat, 0) + self.alpha) / max(denom, 1e-15)
                    table.setdefault(cat, np.zeros(n_classes, dtype=np.float64))[idx_c] = np.log(
                        max(prob, 1e-15)
                    )
            self.cat_log_probs_.append(table)
            self.cat_unseen_log_prob_.append(unseen)

        return self

    def _joint_log_likelihood(self, X):
        # Hitung log P(kelas) + jumlah log P(fitur | kelas) untuk setiap baris.
        # Bentuk log dipakai agar perkalian banyak peluang kecil tidak underflow.
        if self.classes_ is None:
            raise RuntimeError("Model NaiveBayes belum di-fit")
        cols, n_rows, n_cols, _ = self._extract_columns(X, is_fit=False)
        if n_cols != self.n_features_in_:
            raise ValueError(f"Jumlah fitur ({n_cols}) tidak sesuai saat fit ({self.n_features_in_})")

        n_classes = len(self.classes_)
        # Mulai dari log prior kelas, lalu tambahkan kontribusi setiap fitur.
        jll = np.broadcast_to(np.log(self.class_prior_)[None, :], (n_rows, n_classes)).copy()

        # Kontribusi fitur numerik: -0.5 * sum(log(2*pi*var) + (x - mu)^2 / var)
        if self.num_indices_:
            X_num = np.column_stack(
                [np.asarray(cols[j], dtype=np.float64) for j in self.num_indices_]
            )
            nan_mask = np.isnan(X_num)
            log_2pi_var = np.log(2.0 * np.pi * self.var_)  # (C, D_num)
            for idx_c in range(n_classes):
                diff = X_num - self.theta_[idx_c]
                term = -0.5 * (log_2pi_var[idx_c] + (diff ** 2) / self.var_[idx_c])
                if nan_mask.any():
                    # Fitur numerik yang hilang dimarginalisasi: tidak menambah skor.
                    term = np.where(nan_mask, 0.0, term)
                jll[:, idx_c] += np.sum(term, axis=1)

        # Kontribusi fitur kategorikal
        for k, j in enumerate(self.cat_indices_):
            col_clean = self._clean_cat_column(cols[j])
            table = self.cat_log_probs_[k]
            fallback = self.cat_unseen_log_prob_[k]
            # Ambil log peluang kategori per kelas; kategori baru memakai fallback.
            uniq_vals, inverse = np.unique(col_clean, return_inverse=True)
            lookup = np.vstack([table.get(v, fallback) for v in uniq_vals])
            jll += lookup[inverse]

        return jll

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        # Normalisasi skor antar kelas agar menjadi log posterior yang jumlahnya 1.
        return jll - _logsumexp(jll)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        jll = self._joint_log_likelihood(X)
        # MAP: pilih kelas dengan posterior terbesar (setara dengan skor log terbesar).
        return self.classes_[np.argmax(jll, axis=1)]


class PCAScratch:
    """Principal Component Analysis menggunakan SVD (NumPy saja).

    Dipakai pada eksperimen reduksi dimensi untuk mendekorelasi fitur sebelum
    Naive Bayes sehingga asumsi independensi bersyarat lebih terpenuhi.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        explained_var = (s ** 2) / max(n_samples - 1, 1)
        total_var = explained_var.sum()
        ratio = explained_var / total_var if total_var > 0 else np.zeros_like(explained_var)

        if self.n_components is None:
            k = len(s)
        elif isinstance(self.n_components, float) and 0.0 < self.n_components < 1.0:
            cum = np.cumsum(ratio)
            k = int(np.searchsorted(cum, self.n_components) + 1)
            k = min(k, len(s))
        else:
            k = int(self.n_components)
            if k < 1 or k > min(n_samples, n_features):
                raise ValueError("n_components di luar batas dimensi matriks")

        self.n_components_ = k
        self.components_ = vt[:k]
        self.explained_variance_ = explained_var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
