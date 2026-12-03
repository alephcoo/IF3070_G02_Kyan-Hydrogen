"""Visualisasi tree CART dengan parameter top-N (bonus DTL).

top_n   : tampilkan hanya N split terpenting (urut dari penurunan Gini berbobot
          terbesar, diperluas best-first dari root, jadi hasilnya tetap satu pohon utuh).
          Simpul yang tidak diperluas digambar sebagai daun "terpotong".
max_depth: batas kedalaman tampilan (opsional).
"""
import heapq

import matplotlib.pyplot as plt
import numpy as np


def _pilih_simpul(root, top_n, max_depth):
    """Kembalikan himpunan id simpul internal yang diperluas."""
    dipilih, heap, cnt = set(), [], 0
    if not root.is_leaf():
        heapq.heappush(heap, (-root.gain, cnt, 0, root))
    while heap and (top_n is None or len(dipilih) < top_n):
        _, _, depth, node = heapq.heappop(heap)
        dipilih.add(id(node))
        for anak in (node.left, node.right):
            if not anak.is_leaf() and (max_depth is None or depth + 1 < max_depth):
                cnt += 1
                heapq.heappush(heap, (-anak.gain, cnt, depth + 1, anak))
    return dipilih


def plot_tree(model, top_n=7, max_depth=None, figsize=None, title=None, simpan=None):
    root, dipilih = model.root_, None
    dipilih = _pilih_simpul(root, top_n, max_depth)
    pos, daun_ke = {}, [0]

    def atur(node, depth):
        if id(node) in dipilih:
            xl = atur(node.left, depth + 1)
            xr = atur(node.right, depth + 1)
            pos[id(node)] = ((xl + xr) / 2, -depth)
        else:
            pos[id(node)] = (daun_ke[0], -depth)
            daun_ke[0] += 1
        return pos[id(node)][0]

    atur(root, 0)
    lebar = daun_ke[0]
    tinggi = -min(p[1] for p in pos.values()) + 1
    fig, ax = plt.subplots(figsize=figsize or (max(8, lebar * 2.4), max(4, tinggi * 1.9)))
    ax.axis("off")

    def label(node):
        kelas = model.classes_[int(np.argmax(node.counts))]
        info = f"n={node.n}\ngini={node.impurity:.3f}\nkelas={kelas}"
        if id(node) in dipilih:
            nm = model.feature_names_[node.feature]
            tes = f"{nm} == {node.category}" if node.is_cat else f"{nm} <= {node.threshold:.4g}"
            return tes + "\n" + info
        return info

    def gambar(node):
        x, y = pos[id(node)]
        warna = "#cfe8ff" if id(node) in dipilih else ("#d8f0d2" if node.is_leaf() else "#f3e3c3")
        ax.text(x, y, label(node), ha="center", va="center", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.35", fc=warna, ec="#555"))
        if id(node) in dipilih:
            for anak, teks in ((node.left, "ya"), (node.right, "tidak")):
                xc, yc = pos[id(anak)]
                ax.annotate("", xy=(xc, yc + 0.22), xytext=(x, y - 0.22),
                            arrowprops=dict(arrowstyle="-", color="#777"))
                ax.text((x + xc) / 2, (y + yc) / 2 + 0.05, teks, fontsize=7, color="#a33")
                gambar(anak)

    gambar(root)
    ax.set_xlim(-0.8, lebar - 0.2)
    ax.set_ylim(-tinggi + 0.4, 0.6)
    ax.set_title(title or f"CART - {len(dipilih)} split teratas")
    fig.tight_layout()
    if simpan:
        fig.savefig(simpan, dpi=150)
    return fig
