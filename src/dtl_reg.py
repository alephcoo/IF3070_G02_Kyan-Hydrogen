"""Decision Tree Learning (CART untuk REGRESI) from scratch - Tubes 2 IF3070.

Dipakai untuk dataset rating pemain sepak bola (target numerik, metrik RMSE).
Pasangan dari `DecisionTreeCART` (klasifikasi) di dtl.py; kontraknya sama
(fit / predict / save / load) supaya bisa dipakai bergantian di notebook.

Fitur:
- Split biner, kriteria MSE (varians) = penurunan SSE
- Fitur numerik    : threshold = titik tengah antar nilai unik bersebelahan
- Fitur kategorikal: kategori diurutkan menurut rata-rata target, lalu split
  berupa himpunan kategori (urutan ini terbukti optimal untuk kriteria MSE
  pada split biner, sehingga tidak perlu mencoba semua 2^k subset)
- Missing value    : tiap split punya arah default (kiri/kanan) yang dipilih
  saat training (arah yang membuat SSE paling kecil), dipakai juga saat prediksi
- Pre-pruning : max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease
- Post-pruning: ccp_alpha (cost-complexity pruning, sama konsepnya dengan sklearn)
- Save/load   : pickle (dari BaseModel) dan JSON

Hanya memakai NumPy untuk perhitungan.
"""
import json

import numpy as np

try:
    from .dtl import DecisionTreeCART, _kolom_null, _np_ke_py
except ImportError:  # dijalankan sebagai skrip biasa
    from dtl import DecisionTreeCART, _kolom_null, _np_ke_py


class RegNode:
    """Satu simpul tree regresi. Daun jika feature is None."""

    def __init__(self, yv, n_total):
        self.n = int(len(yv))
        self.value = float(yv.mean())              # prediksi simpul = rata-rata target
        self.impurity = float(yv.var())            # MSE simpul terhadap rata-ratanya
        self.n_total = n_total
        self.feature = None
        self.is_cat = False
        self.threshold = None                      # numerik: x <= threshold -> kiri
        self.category = None                       # kategorikal: x in himpunan -> kiri
        self.default_left = True
        self.left = None
        self.right = None
        self.gain = 0.0                            # penurunan impurity berbobot (N_t/N)

    def is_leaf(self):
        return self.feature is None

    def to_dict(self):
        d = {"n": self.n, "value": self.value, "impurity": self.impurity,
             "n_total": self.n_total}
        if not self.is_leaf():
            d.update(
                feature=self.feature, is_cat=self.is_cat, threshold=self.threshold,
                category=self.category, default_left=self.default_left, gain=self.gain,
                left=self.left.to_dict(), right=self.right.to_dict(),
            )
        return d

    @classmethod
    def from_dict(cls, d):
        node = cls.__new__(cls)
        node.n, node.value = d["n"], d["value"]
        node.impurity, node.n_total = d["impurity"], d["n_total"]
        node.feature = d.get("feature")
        node.is_cat = d.get("is_cat", False)
        node.threshold = d.get("threshold")
        node.category = d.get("category")
        node.default_left = d.get("default_left", True)
        node.gain = d.get("gain", 0.0)
        node.left = cls.from_dict(d["left"]) if "left" in d else None
        node.right = cls.from_dict(d["right"]) if "right" in d else None
        return node


class DecisionTreeRegressorCART(DecisionTreeCART):
    """CART regresi. Mewarisi util (_ke_kolom, pruning, get_depth, ...) dari klasifier."""

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_impurity_decrease=0.0, ccp_alpha=0.0, random_state=42):
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf,
                         min_impurity_decrease=min_impurity_decrease,
                         ccp_alpha=ccp_alpha, random_state=random_state)

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        cols = self._ke_kolom(X, fit=True)
        y = np.asarray(y, dtype=float)
        if np.isnan(y).any():
            raise ValueError("target mengandung NaN")
        self.y_ = y - y.mean()          # target dipusatkan: cumsum lebih stabil secara numerik
        self.y_offset_ = float(y.mean())
        self.n_ = len(y)
        self.null_ = [_kolom_null(a) for a in cols]
        self._imp = np.zeros(len(cols))
        self.root_ = self._bangun(cols, self.y_, np.arange(self.n_), 0)
        if self.ccp_alpha > 0:
            self._pangkas_ccp()
        total = self._imp.sum()
        self.feature_importances_ = self._imp / total if total > 0 else self._imp
        del self.null_, self._imp, self.y_
        return self

    @staticmethod
    def _mask_kiri(x, null, is_cat, nilai, default_left):
        m = np.zeros(len(x), dtype=bool)
        ok = ~null
        if is_cat:
            m[ok] = np.isin(x[ok], list(nilai))
        else:
            m[ok] = x[ok] <= nilai
        m[null] = default_left
        return m

    def _bangun(self, cols, y, idx, depth):
        yv = y[idx] + self.y_offset_                 # kembalikan ke skala asli untuk nilai simpul
        node = RegNode(yv, self.n_)
        berhenti = (
            node.impurity <= 1e-12
            or node.n < self.min_samples_split
            or node.n < 2 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        )
        if berhenti:
            return node
        best = self._cari_split(cols, y, idx, node)
        if best is None:
            return node
        f, is_cat, nilai, default_left, gain = best
        if gain < self.min_impurity_decrease:
            return node

        kiri = self._mask_kiri(cols[f][idx], self.null_[f][idx], is_cat, nilai, default_left)
        if kiri.all() or not kiri.any():             # pengaman: split harus memisahkan data
            return node
        node.feature, node.is_cat, node.default_left, node.gain = f, is_cat, default_left, gain
        if is_cat:
            node.category = [v for v in nilai]
        else:
            node.threshold = float(nilai)
        self._imp[f] += gain * self.n_
        node.left = self._bangun(cols, y, idx[kiri], depth + 1)
        node.right = self._bangun(cols, y, idx[~kiri], depth + 1)
        return node

    def _cari_split(self, cols, y, idx, node):
        n = len(idx)
        yn = y[idx]
        sum_all, sq_all = yn.sum(), (yn ** 2).sum()
        sse_parent = sq_all - sum_all ** 2 / n
        best, best_val = None, -np.inf   # skor = sL^2/nL + sR^2/nR, makin besar makin baik
        msl = self.min_samples_leaf

        for f, x_all in enumerate(cols):
            x = x_all[idx]
            null = self.null_[f][idx]
            tahu = ~null
            if tahu.sum() < 2:
                continue
            xk, yk = x[tahu], yn[tahu]
            m_n, m_s = float(null.sum()), float(yn[null].sum())
            t_n, t_s = float(len(yk)), float(yk.sum())

            if self.is_cat_[f]:
                kat, inv = np.unique(xk, return_inverse=True)
                if len(kat) < 2:
                    continue
                cn = np.bincount(inv, minlength=len(kat)).astype(float)
                cs = np.bincount(inv, weights=yk, minlength=len(kat))
                urut = np.argsort(cs / cn, kind="stable")        # urut menurut rata-rata target
                Ln = np.cumsum(cn[urut])[:-1]
                Ls = np.cumsum(cs[urut])[:-1]
                kat_urut = kat[urut]
                kandidat = [list(kat_urut[: i + 1]) for i in range(len(Ln))]
            else:
                order = np.argsort(xk, kind="stable")
                xs, ys = xk[order], yk[order]
                beda = xs[1:] > xs[:-1]
                if not beda.any():
                    continue
                Ln = np.arange(1, len(xs), dtype=float)[beda]
                Ls = np.cumsum(ys)[:-1][beda]
                a, b = xs[:-1][beda], xs[1:][beda]
                kandidat = (a + b) / 2.0
                kandidat = np.where(kandidat >= b, a, kandidat)  # jaga presisi float

            Rn, Rs = t_n - Ln, t_s - Ls
            for ke_kiri in (True, False):
                nl = Ln + m_n if ke_kiri else Ln
                sl = Ls + m_s if ke_kiri else Ls
                nr = Rn if ke_kiri else Rn + m_n
                sr = Rs if ke_kiri else Rs + m_s
                ok = (nl >= msl) & (nr >= msl)
                if not ok.any():
                    continue
                skor = np.full(len(nl), -np.inf)
                skor[ok] = sl[ok] ** 2 / nl[ok] + sr[ok] ** 2 / nr[ok]
                j = int(np.argmax(skor))
                if skor[j] > best_val + 1e-12:
                    best_val = skor[j]
                    best = (f, self.is_cat_[f], kandidat[j], ke_kiri)

        if best is None:
            return None
        sse_anak = sq_all - best_val
        gain = (sse_parent - sse_anak) / self.n_    # = (N_t/N) * (impurity - impurity anak berbobot)
        return best + (max(gain, 0.0),)

    # ----------------------------------------------------------- predict
    def predict(self, X):
        cols = self._ke_kolom(X)
        n = len(cols[0])
        hasil = np.zeros(n)
        self._turun(self.root_, cols, np.arange(n), hasil)
        return hasil

    def predict_proba(self, X):
        raise NotImplementedError("model regresi tidak punya predict_proba; pakai predict")

    def _turun(self, node, cols, idx, hasil):
        if len(idx) == 0:
            return
        if node.is_leaf():
            hasil[idx] = node.value
            return
        x = cols[node.feature][idx]
        nilai = node.category if node.is_cat else node.threshold
        m = self._mask_kiri(x, _kolom_null(x), node.is_cat, nilai, node.default_left)
        self._turun(node.left, cols, idx[m], hasil)
        self._turun(node.right, cols, idx[~m], hasil)

    # -------------------------------------------------------------- info
    def export_text(self, max_depth=None):
        baris = []

        def jalan(n, depth, prefix):
            if n.is_leaf() or (max_depth is not None and depth >= max_depth):
                baris.append(f"{prefix}nilai={n.value:.3f} (n={n.n}, mse={n.impurity:.3f})")
                return
            nm = self.feature_names_[n.feature]
            if n.is_cat:
                kat = ", ".join(map(str, n.category[:4])) + (", ..." if len(n.category) > 4 else "")
                kiri, kanan = f"{nm} in {{{kat}}}", f"{nm} not in {{{kat}}}"
            else:
                kiri, kanan = f"{nm} <= {n.threshold:.4g}", f"{nm} > {n.threshold:.4g}"
            baris.append(f"{prefix}[{kiri}] (n={n.n}, mse={n.impurity:.3f}, missing->"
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
        m.feature_names_ = d["feature_names"]
        m.is_cat_ = d["is_cat"]
        m.feature_importances_ = np.array(d["importances"])
        m.root_ = RegNode.from_dict(d["tree"])
        m.n_ = m.root_.n_total
        return m