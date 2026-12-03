"""Decision Tree Learning (CART) from scratch - Tubes 2 IF3070.

Fitur:
- Split biner dengan Gini impurity (CART)
- Fitur numerik  : threshold = titik tengah antar nilai unik bersebelahan
- Fitur kategorikal : split "kategori == v" vs "bukan v"
- Missing value : tiap split punya arah default (kiri/kanan) yang dipilih saat
  training (arah yang membuat Gini paling kecil), dipakai juga saat prediksi
- Pre-pruning : max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease
- Post-pruning : ccp_alpha (cost-complexity pruning)
- Save/load : pickle (dari BaseModel) dan JSON

Hanya memakai NumPy untuk perhitungan. DataFrame pandas boleh dikirim ke fit/predict
(dibaca lewat atribut .columns / .to_numpy saja).
"""
import json

import numpy as np

try:
    from .base import BaseModel
except ImportError:  # dijalankan sebagai skrip biasa
    from base import BaseModel


class Node:
    """Satu simpul tree. Daun jika feature is None."""

    def __init__(self, counts, n_total):
        self.counts = counts                # jumlah sampel per kelas di simpul ini
        self.n = int(counts.sum())
        self.impurity = gini(counts)
        self.n_total = n_total              # jumlah sampel seluruh data training
        self.feature = None                 # indeks fitur split
        self.is_cat = False
        self.threshold = None               # numerik: x <= threshold -> kiri
        self.category = None                # kategorikal: x == category -> kiri
        self.default_left = True            # arah untuk nilai missing
        self.left = None
        self.right = None
        self.gain = 0.0                     # penurunan impurity berbobot (N_t/N)

    def is_leaf(self):
        return self.feature is None

    def to_dict(self):
        d = {"counts": self.counts.tolist(), "n_total": self.n_total}
        if not self.is_leaf():
            d.update(
                feature=self.feature, is_cat=self.is_cat, threshold=self.threshold,
                category=self.category, default_left=self.default_left, gain=self.gain,
                left=self.left.to_dict(), right=self.right.to_dict(),
            )
        return d

    @classmethod
    def from_dict(cls, d):
        node = cls(np.array(d["counts"], dtype=float), d["n_total"])
        if "feature" in d:
            node.feature = d["feature"]
            node.is_cat = d["is_cat"]
            node.threshold = d["threshold"]
            node.category = d["category"]
            node.default_left = d["default_left"]
            node.gain = d["gain"]
            node.left = cls.from_dict(d["left"])
            node.right = cls.from_dict(d["right"])
        return node


def _np_ke_py(o):
    """Bantu json.dump: ubah tipe numpy jadi tipe Python biasa."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} tidak bisa diubah ke JSON")


def gini(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return float(1.0 - np.sum(p * p))


def _kolom_null(a):
    """Mask True untuk nilai yang hilang (NaN/None)."""
    if a.dtype.kind == "f":
        return np.isnan(a)
    return np.array([v is None or v != v for v in a], dtype=bool)


class DecisionTreeCART(BaseModel):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_impurity_decrease=0.0, ccp_alpha=0.0, random_state=42):
        super().__init__(random_state)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha
        self.root_ = None
        self.classes_ = None
        self.feature_names_ = None
        self.is_cat_ = None
        self.feature_importances_ = None

    # ------------------------------------------------------------------ data
    def _ke_kolom(self, X, fit=False):
        """Ubah X (DataFrame / ndarray) jadi list kolom numpy per fitur."""
        if hasattr(X, "columns"):
            names = [str(c) for c in X.columns]
            cols = [X[c].to_numpy() for c in X.columns]
        else:
            X = np.asarray(X)
            names = [f"x{i}" for i in range(X.shape[1])]
            cols = [X[:, i] for i in range(X.shape[1])]
        out, is_cat = [], []
        for a in cols:
            if a.dtype.kind in "biuf":
                out.append(a.astype(float))
                is_cat.append(False)
            else:
                out.append(np.asarray(a, dtype=object))
                is_cat.append(True)
        if fit:
            self.feature_names_ = names
            self.is_cat_ = is_cat
        else:
            if len(out) != len(self.is_cat_):
                raise ValueError("jumlah fitur beda dengan saat fit")
            # kolom yang numerik saat fit tapi terbaca object di sini -> paksa float
            for i, c in enumerate(self.is_cat_):
                if not c and out[i].dtype.kind != "f":
                    out[i] = out[i].astype(float)
        return out

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        cols = self._ke_kolom(X, fit=True)
        y = np.asarray(y)
        self.classes_, yi = np.unique(y, return_inverse=True)
        self.k_ = len(self.classes_)
        self.n_ = len(yi)
        self.null_ = [_kolom_null(a) for a in cols]
        self._imp = np.zeros(len(cols))
        self.root_ = self._bangun(cols, yi, np.arange(self.n_), 0)
        if self.ccp_alpha > 0:
            self._pangkas_ccp()
        total = self._imp.sum()
        self.feature_importances_ = self._imp / total if total > 0 else self._imp
        del self.null_, self._imp
        return self

    def _hitung(self, yi, idx):
        return np.bincount(yi[idx], minlength=self.k_).astype(float)

    def _bangun(self, cols, yi, idx, depth):
        node = Node(self._hitung(yi, idx), self.n_)
        berhenti = (
            node.impurity <= 1e-12
            or node.n < self.min_samples_split
            or node.n < 2 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        )
        if berhenti:
            return node
        best = self._cari_split(cols, yi, idx, node)
        if best is None:
            return node
        f, is_cat, nilai, default_left, gain = best
        if gain < self.min_impurity_decrease:
            return node

        kiri_mask = self._mask_kiri(cols[f][idx], self.null_[f][idx], is_cat, nilai, default_left)
        node.feature, node.is_cat, node.default_left, node.gain = f, is_cat, default_left, gain
        if is_cat:
            node.category = nilai
        else:
            node.threshold = float(nilai)
        self._imp[f] += gain * self.n_  # gain sudah dibagi N; kembalikan ke skala jumlah sampel
        node.left = self._bangun(cols, yi, idx[kiri_mask], depth + 1)
        node.right = self._bangun(cols, yi, idx[~kiri_mask], depth + 1)
        return node

    @staticmethod
    def _mask_kiri(x, null, is_cat, nilai, default_left):
        if is_cat:
            m = np.zeros(len(x), dtype=bool)
            ok = ~null
            m[ok] = x[ok] == nilai
        else:
            m = np.zeros(len(x), dtype=bool)
            ok = ~null
            m[ok] = x[ok] <= nilai
        m[null] = default_left
        return m

    def _cari_split(self, cols, yi, idx, node):
        n = len(idx)
        yn = yi[idx]
        parent_score = node.impurity
        best = None
        best_val = -np.inf  # nilai (sum_c^2/n_kiri + sum_c^2/n_kanan), makin besar makin baik
        msl = self.min_samples_leaf

        for f, x_all in enumerate(cols):
            x = x_all[idx]
            null = self.null_[f][idx]
            tahu = ~null
            if tahu.sum() < 2:
                continue
            xk, yk = x[tahu], yn[tahu]
            m_counts = np.bincount(yn[null], minlength=self.k_).astype(float)
            t_counts = np.bincount(yk, minlength=self.k_).astype(float)

            if self.is_cat_[f]:
                kat, inv = np.unique(xk, return_inverse=True)
                if len(kat) < 2:
                    continue
                L = np.zeros((len(kat), self.k_))
                np.add.at(L, (inv, yk), 1)
                kandidat = kat
            else:
                order = np.argsort(xk, kind="stable")
                xs, ys = xk[order], yk[order]
                beda = xs[1:] > xs[:-1]
                if not beda.any():
                    continue
                oh = np.zeros((len(xs), self.k_))
                oh[np.arange(len(xs)), ys] = 1
                cum = np.cumsum(oh, axis=0)[:-1]
                L = cum[beda]
                a, b = xs[:-1][beda], xs[1:][beda]
                kandidat = (a + b) / 2.0
                kandidat = np.where(kandidat >= b, a, kandidat)  # jaga presisi float

            R = t_counts - L
            for ke_kiri in (True, False):
                Lc = L + m_counts if ke_kiri else L
                Rc = R if ke_kiri else R + m_counts
                nl, nr = Lc.sum(1), Rc.sum(1)
                ok = (nl >= msl) & (nr >= msl)
                if not ok.any():
                    continue
                skor = np.full(len(nl), -np.inf)
                skor[ok] = (Lc[ok] ** 2).sum(1) / nl[ok] + (Rc[ok] ** 2).sum(1) / nr[ok]
                j = int(np.argmax(skor))
                if skor[j] > best_val + 1e-12:
                    best_val = skor[j]
                    best = (f, self.is_cat_[f], kandidat[j], ke_kiri)

        if best is None:
            return None
        gini_anak = 1.0 - best_val / n
        gain = (n / self.n_) * (parent_score - gini_anak)
        return best + (gain,)

    # ------------------------------------------------------------ pruning
    def _pangkas_ccp(self):
        """Cost-complexity pruning (weakest-link), konsep sama dengan sklearn."""
        while not self.root_.is_leaf():
            kandidat = []

            def info(node):
                if node.is_leaf():
                    return node.impurity * node.n / self.n_, 1
                rl, nl = info(node.left)
                rr, nr = info(node.right)
                r_sub, n_daun = rl + rr, nl + nr
                r_node = node.impurity * node.n / self.n_
                kandidat.append(((r_node - r_sub) / (n_daun - 1), id(node), node))
                return r_sub, n_daun

            info(self.root_)
            alpha_min = min(k[0] for k in kandidat)
            if alpha_min > self.ccp_alpha:
                break
            for alpha, _, node in kandidat:
                if alpha <= alpha_min + 1e-15:
                    node.feature = node.left = node.right = None
                    node.threshold = node.category = None
                    node.gain = 0.0

    # ----------------------------------------------------------- predict
    def predict_proba(self, X):
        cols = self._ke_kolom(X)
        n = len(cols[0])
        hasil = np.zeros((n, self.k_))
        self._turun(self.root_, cols, np.arange(n), hasil)
        return hasil

    def _turun(self, node, cols, idx, hasil):
        if len(idx) == 0:
            return
        if node.is_leaf():
            hasil[idx] = node.counts / node.counts.sum()
            return
        x = cols[node.feature][idx]
        m = self._mask_kiri(x, _kolom_null(x), node.is_cat,
                            node.category if node.is_cat else node.threshold, node.default_left)
        self._turun(node.left, cols, idx[m], hasil)
        self._turun(node.right, cols, idx[~m], hasil)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # -------------------------------------------------------------- info
    def get_depth(self):
        def d(n):
            return 0 if n.is_leaf() else 1 + max(d(n.left), d(n.right))
        return d(self.root_)

    def get_n_leaves(self):
        def d(n):
            return 1 if n.is_leaf() else d(n.left) + d(n.right)
        return d(self.root_)

    def get_n_nodes(self):
        def d(n):
            return 1 if n.is_leaf() else 1 + d(n.left) + d(n.right)
        return d(self.root_)

    def export_text(self, max_depth=None):
        baris = []

        def jalan(n, depth, prefix):
            if n.is_leaf() or (max_depth is not None and depth >= max_depth):
                baris.append(f"{prefix}kelas={self.classes_[np.argmax(n.counts)]} "
                             f"(n={n.n}, gini={n.impurity:.3f})")
                return
            nm = self.feature_names_[n.feature]
            if n.is_cat:
                kiri, kanan = f"{nm} == {n.category}", f"{nm} != {n.category}"
            else:
                kiri, kanan = f"{nm} <= {n.threshold:.4g}", f"{nm} > {n.threshold:.4g}"
            baris.append(f"{prefix}[{kiri}] (n={n.n}, gini={n.impurity:.3f}, missing->"
                         f"{'kiri' if n.default_left else 'kanan'})")
            jalan(n.left, depth + 1, prefix + "|   ")
            jalan(n.right, depth + 1, prefix + "|   ")

        jalan(self.root_, 0, "")
        return "\n".join(baris)

    # -------------------------------------------------------------- JSON
    def save_json(self, filepath):
        data = {
            "params": dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                           min_samples_leaf=self.min_samples_leaf,
                           min_impurity_decrease=self.min_impurity_decrease,
                           ccp_alpha=self.ccp_alpha, random_state=self.random_state),
            "classes": self.classes_.tolist(),
            "feature_names": self.feature_names_,
            "is_cat": self.is_cat_,
            "importances": self.feature_importances_.tolist(),
            "tree": self.root_.to_dict(),
        }
        with open(filepath, "w") as f:
            json.dump(data, f, default=_np_ke_py)

    @classmethod
    def load_json(cls, filepath):
        with open(filepath) as f:
            d = json.load(f)
        m = cls(**d["params"])
        m.classes_ = np.array(d["classes"])
        m.k_ = len(m.classes_)
        m.feature_names_ = d["feature_names"]
        m.is_cat_ = d["is_cat"]
        m.feature_importances_ = np.array(d["importances"])
        m.root_ = Node.from_dict(d["tree"])
        m.n_ = m.root_.n_total
        return m
