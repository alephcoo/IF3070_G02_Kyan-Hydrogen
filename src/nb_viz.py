"""Visualisasi graf hubungan antarfitur dan variabel kelas untuk Naive Bayes.

Menghasilkan dua panel:
1. Struktur graf Naive Bayes (Y -> X_i) pada top-k fitur terkuat terhadap target.
2. Graf korelasi aktual antarfitur & kelas pada data train yang memperlihatkan
   pasangan fitur yang saling berkorelasi (pelanggaran asumsi independensi bersyarat).
"""
import matplotlib.pyplot as plt
import numpy as np


def plot_nb_feature_graph(X_train, y_train, feature_names, top_k=12, corr_threshold=0.35, save_path=None):
    # Konversi ke array numerik agar perhitungan korelasi dapat dilakukan dengan NumPy.
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    names = list(feature_names)

    # Korelasi Pearson absolut mengukur kekuatan hubungan linear fitur dengan kelas.
    # Perhitungan memakai data train saja agar grafik tidak melihat data evaluasi.
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    corr_y = np.divide(np.abs(Xc.T @ yc), denom, out=np.zeros(X.shape[1]), where=denom > 0)

    # Pilih fitur teratas untuk menjaga graf tetap ringkas dan mudah dibaca.
    top_idx = np.argsort(corr_y)[::-1][:top_k]
    sub_X = X[:, top_idx]
    sub_names = [names[i] for i in top_idx]
    sub_cy = corr_y[top_idx]
    corr_mat = np.corrcoef(sub_X, rowvar=False)

    # Letakkan fitur melingkar dengan kelas sebagai simpul pusat.
    angles = np.linspace(0, 2 * np.pi, top_k, endpoint=False) + np.pi / 2
    radius = 1.0
    pos = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))

    for panel_idx, ax in enumerate(axes):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-1.62, 1.62)
        ax.set_ylim(-1.48, 1.48)

        # Panel kanan menambahkan garis merah untuk pasangan fitur yang berkorelasi
        # kuat; garis ini menandai hubungan yang tidak digambarkan asumsi Naive Bayes.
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

        # Panah biru mengikuti struktur Naive Bayes: kelas menjadi induk setiap fitur.
        # Lebar panah mengikuti kekuatan korelasi fitur terhadap target.
        for i in range(top_k):
            w = float(sub_cy[i])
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
                    lw=1.0 + 3.2 * (w / max(float(sub_cy.max()), 1e-6)),
                    alpha=0.82,
                ),
                zorder=2,
            )

        # Simpul pusat mewakili variabel kelas yang menjadi target klasifikasi.
        center_circle = plt.Circle((0, 0), 0.19, facecolor="#1e3a8a", edgecolor="#0f172a", lw=1.6, zorder=4)
        ax.add_patch(center_circle)
        ax.text(0, 0, "target\n(Kelas)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=5)

        # Tiap simpul fitur diberi label ringkas F1, F2, ...; nama asli dan
        # korelasinya ditampilkan di luar lingkaran sebagai keterangan.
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
                f"{short_name}\n(|r|={sub_cy[i]:.2f})",
                ha="center",
                va="center",
                fontsize=7.8,
                color="#1f2937",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
                zorder=6,
            )

    axes[0].set_title(
        "Asumsi Struktur Naive Bayes\n(Fitur Independen Bersyarat terhadap Kelas)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[1].set_title(
        f"Hubungan Aktual Antarfitur & Kelas\n(Garis merah putus-putus: korelasi antarfitur |r| >= {corr_threshold})",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle(
        f"Graf Hubungan Top-{top_k} Fitur dan Variabel Kelas (Klasifikasi Phishing)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path is not None:
        # Simpan gambar jika lokasi keluaran diberikan; tetap kembalikan figure
        # agar pemanggil bisa menampilkan atau mengatur tampilannya lebih lanjut.
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig
