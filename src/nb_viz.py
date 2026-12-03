"""Gambar struktur dependensi dan peringkat fitur untuk model Naive Bayes.

Graf yang digambar adalah struktur model Naive Bayes, bukan korelasi empiris
antarfitur: kelas menjadi parent bagi setiap atribut. Fitur dipilih untuk
ditampilkan berdasarkan skor mutual information yang sudah dihitung pada train.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def plot_naive_bayes_graph(mi_scores, top_n=20, output_path="output/naive_bayes_graph.png"):
    """Gambar struktur Naive Bayes untuk top-N fitur berdasarkan MI train.

    Sisi ``target -> feature`` menyatakan probabilitas kondisional
    ``P(feature | target)``. Tidak ada sisi antarfitur karena Naive Bayes
    mengasumsikan fitur independen setelah kelas diketahui.
    """
    # Periksa format input lebih dulu agar kesalahan pemanggilan mudah dipahami.
    # API menerima tabel ranking MI dengan satu baris per fitur.
    required = {"feature", "mutual_information"}
    if not required.issubset(mi_scores.columns):
        raise ValueError("mi_scores harus memiliki kolom feature dan mutual_information")
    if top_n <= 0:
        raise ValueError("top_n harus bilangan positif")

    # Urutkan fitur dengan informasi tertinggi; top_n dapat diubah saat demo.
    ranked = mi_scores.sort_values("mutual_information", ascending=False).head(top_n)
    if ranked.empty:
        raise ValueError("Tidak ada fitur untuk divisualisasikan")

    # Tinggi gambar bertambah seiring top_n agar label tidak terlalu rapat.
    count = len(ranked)
    # Tata letak satu kolom menjaga label dan panah tetap terbaca untuk top-N besar.
    row_step = 0.88 / max(count - 1, 1)
    box_height = min(0.04, row_step * 0.80) if count > 1 else 0.06
    fig_height = max(7, 0.52 * count + 2.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    # Gambar memakai koordinat relatif 0..1, sehingga ukuran kanvas tidak
    # mengubah hubungan topologis graf.
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        f"Graf Naive Bayes: target ke top-{count} fitur (kuning = top-5 MI train)",
        fontsize=15,
        pad=18,
    )

    # Node kelas ditempatkan di kiri; node atribut berada di kanan.
    target_xy = (0.16, 0.5)
    # Kotak biru adalah variabel kelas target yang menjadi parent graf.
    target_box = FancyBboxPatch(
        (target_xy[0] - 0.105, target_xy[1] - 0.035),
        0.21,
        0.07,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor="#25476a",
        edgecolor="#16324f",
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(target_box)
    ax.text(*target_xy, "Kelas: target", ha="center", va="center", color="white", weight="bold", zorder=4)

    # Lima fitur ber-MI tertinggi diberi warna berbeda agar ranking menonjol.
    feature_y = [0.94 - i * row_step for i in range(count)]
    top5_features = set(ranked.head(min(5, count))["feature"])
    for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
        x = 0.72
        y = feature_y[rank - 1]
        feature = str(row["feature"])
        score = float(row["mutual_information"])

        # Arah panah dari kelas ke fitur menyatakan P(fitur | kelas), bukan
        # hubungan kausal atau dependensi langsung antarfitur.
        arrow = FancyArrowPatch(
            (target_xy[0] + 0.105, target_xy[1]),
            (x - 0.21, y),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.0,
            color="#72869a",
            alpha=0.72,
            connectionstyle="arc3,rad=0.0",
            zorder=1,
        )
        ax.add_patch(arrow)

        # Warna kuning menyoroti lima skor MI tertinggi; biru muda fitur lain.
        face = "#f4c95d" if feature in top5_features else "#dce8f2"
        box = FancyBboxPatch(
            (x - 0.21, y - box_height / 2),
            0.42,
            box_height,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=face,
            edgecolor="#506b84",
            linewidth=0.9,
            zorder=2,
        )
        ax.add_patch(box)
        # Label menampilkan peringkat dan nilai MI, bukan probabilitas model.
        ax.text(
            x,
            y,
            f"{rank}. {feature}\nMI={score:.4f}",
            ha="center",
            va="center",
            fontsize=8,
            color="#182b3a",
            zorder=3,
        )

    # Simpan PNG ke lokasi yang diminta; buat folder output jika belum ada.
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Simpan resolusi tinggi untuk laporan/demo; objek fig dan ax tetap
    # dikembalikan agar pemanggil dapat menampilkan gambar di notebook.
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    # Kembalikan objek plot agar notebook bisa menampilkannya langsung.
    return fig, ax
