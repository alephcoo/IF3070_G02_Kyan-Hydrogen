"""Visualisasi graf hubungan antarfitur dan variabel kelas untuk Naive Bayes.

Menghasilkan dua panel:
1. Struktur graf Naive Bayes (Y -> X_i) pada top-k fitur terkuat terhadap target.
2. Graf korelasi aktual antarfitur & kelas pada data train yang memperlihatkan
   pasangan fitur yang saling berkorelasi (pelanggaran asumsi independensi bersyarat).
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import mutual_info_classif


def plot_nb_feature_graph(
    X_train,
    y_train,
    feature_names,
    top_k=20,
    corr_threshold=0.35,
    save_path=None,
    mi_scores=None,
    random_state=42,
):
    """Gambar struktur NB dan korelasi aktual untuk fitur top-k.

    Fitur diurutkan menggunakan mutual information terhadap kelas. Panel kiri
    memperlihatkan struktur asumsi NB (target -> fitur); panel kanan menambahkan
    sisi antarfitur dengan korelasi Pearson absolut minimal ``corr_threshold``.
    Skor MI dapat diberikan dari perhitungan train sebelumnya agar ranking sama
    persis dengan eksperimen feature selection.
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    names = list(feature_names)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X_train harus matriks dan y_train satu label per baris")
    if len(names) != X.shape[1]:
        raise ValueError("feature_names harus memiliki satu nama untuk setiap kolom X_train")
    if top_k < 1:
        raise ValueError("top_k harus bilangan positif")
    if not 0 <= corr_threshold <= 1:
        raise ValueError("corr_threshold harus berada pada rentang [0, 1]")

    # MI dipakai untuk memilih fitur yang berasosiasi dengan kelas. Bila skor
    # sudah dihitung sebelumnya, gunakan agar pemilihan fitur sama dengan notebook.
    if mi_scores is None:
        mi_scores = mutual_info_classif(X, y, random_state=random_state)
    mi_scores = np.asarray(mi_scores, dtype=np.float64)
    if mi_scores.shape != (X.shape[1],):
        raise ValueError("mi_scores harus berisi satu skor untuk setiap fitur")

    # Korelasi ini hanya dipakai untuk sisi antarfitur di panel kanan.
    Xc = X - X.mean(axis=0)
    top_k = min(top_k, X.shape[1])
    top_idx = np.argsort(mi_scores, kind="stable")[::-1][:top_k]
    sub_X = X[:, top_idx]
    sub_names = [names[i] for i in top_idx]
    sub_mi = mi_scores[top_idx]
    corr_mat = np.corrcoef(sub_X, rowvar=False) if top_k > 1 else np.ones((1, 1))

    angles = np.linspace(0, 2 * np.pi, top_k, endpoint=False) + np.pi / 2
    radius = 1.0
    pos = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))

    for panel_idx, ax in enumerate(axes):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-1.62, 1.62)
        ax.set_ylim(-1.48, 1.48)

        # Panel kanan: gambar sisi korelasi antarfitur |r| >= corr_threshold terlebih dahulu
        if panel_idx == 1:
            for i in range(top_k):
                for j in range(i + 1, top_k):
                    r_ij = abs(float(corr_mat[i, j]))
                    if r_ij >= corr_threshold:
                        ax.plot(
                            [pos[i, 0], pos[j, 0]],
                            [pos[i, 1], pos[j, 1]],
                            color="#c53030",
                            linestyle="--",
                            linewidth=1.0 + 2.8 * (r_ij - corr_threshold) / max(1.0 - corr_threshold, 1e-6),
                            alpha=0.65,
                            zorder=1,
                        )

        # Sisi target -> fitur menggambarkan struktur Naive Bayes, bukan klaim kausal.
        for i in range(top_k):
            w = float(sub_mi[i])
            dx, dy = pos[i, 0], pos[i, 1]
            norm = np.hypot(dx, dy)
            start_x, start_y = 0.20 * dx / norm, 0.20 * dy / norm
            end_x, end_y = 0.84 * dx / norm, 0.84 * dy / norm
            ax.annotate(
                "",
                xy=(end_x, end_y),
                xytext=(start_x, start_y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#2b6cb0",
                    lw=1.0 + 3.2 * (w / max(float(sub_mi.max()), 1e-6)),
                    alpha=0.82,
                ),
                zorder=2,
            )

        # Simpul pusat: Variabel Kelas (target)
        center_circle = plt.Circle((0, 0), 0.19, facecolor="#1e3a8a", edgecolor="#0f172a", lw=1.6, zorder=4)
        ax.add_patch(center_circle)
        ax.text(0, 0, "target\n(Kelas)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=5)

        # Simpul fitur mengelilingi kelas
        for i in range(top_k):
            x, y_coord = pos[i, 0], pos[i, 1]
            node = plt.Circle((x, y_coord), 0.13, facecolor="#ebf8ff", edgecolor="#2b6cb0", lw=1.4, zorder=4)
            ax.add_patch(node)
            ax.text(x, y_coord, f"F{i+1}", ha="center", va="center", color="#1a365d", fontsize=8.5, fontweight="bold", zorder=5)

            lx, ly = 1.25 * np.cos(angles[i]), 1.25 * np.sin(angles[i])
            short_name = sub_names[i] if len(sub_names[i]) <= 22 else sub_names[i][:20] + ".."
            ax.text(
                lx,
                ly,
                f"{short_name}\n(MI={sub_mi[i]:.3f})",
                ha="center",
                va="center",
                fontsize=7.8,
                color="#1f2937",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
                zorder=6,
            )

    axes[0].set_title(
        "Struktur Naive Bayes\n(target -> fitur; independensi kondisional)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[1].set_title(
        f"Korelasi Aktual Antarfitur\n(Garis merah putus-putus: |r| >= {corr_threshold})",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle(
        f"Graf Hubungan Top-{top_k} Fitur dan Variabel Kelas (peringkat MI train)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path is not None:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig
