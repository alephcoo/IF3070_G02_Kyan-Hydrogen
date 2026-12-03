"""Preprocessing dan eksperimen untuk model Naive Bayes phishing.

NaiveBayes scratch hanya menerima atribut kategorikal. Karena itu, eksperimen
ini membangun kode kategori yang sama untuk kedua model: fitur numerik kontinu
diubah menjadi bin kuantil, sedangkan kategori dan angka berkardinalitas
rendah menjadi kode integer. Batas bin, modus, median, MI, scaler, dan PCA
selalu dipelajari dari bagian training yang sesuai.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

from .naive_bayes import NaiveBayes


def _categorical_codes(train_df, valid_df, target="target", id_col="id", n_bins=10):
    """Siapkan matriks kategori untuk scratch NB dan ``CategoricalNB``.

    Fungsi menerima DataFrame train dan validation yang sudah dipisahkan.
    Ia mengembalikan dua matriks integer dengan urutan fitur yang sama, nama
    fitur, dan ringkasan jenis transformasi. Seluruh nilai yang dipelajari
    (imputasi, batas kuantil, dan kamus kategori) berasal dari train.
    """
    # Kolom ID bukan prediktor. Sisakan nama fitur agar urutan kolom hasil
    # encoding konsisten pada train dan validation.
    features = [c for c in train_df.columns if c not in {target, id_col}]
    train_codes = np.empty((len(train_df), len(features)), dtype=np.int64)
    valid_codes = np.empty((len(valid_df), len(features)), dtype=np.int64)
    representation = {}

    for j, column in enumerate(features):
        train_col = train_df[column]
        valid_col = valid_df[column]
        # Terima fitur numerik meski dtype awalnya object, selama nilai non-kosong
        # semuanya bisa dibaca sebagai angka.
        train_num = pd.to_numeric(train_col, errors="coerce")
        # Jika seluruh nilai non-missing berhasil dikonversi, perlakukan kolom
        # sebagai numerik. Jika tidak, gunakan jalur kategori teks.
        is_numeric = train_num.notna().sum() == train_col.notna().sum() and train_col.notna().any()

        if is_numeric:
            # Median dihitung dari train; nilai kosong validation memakai median
            # yang sama agar tidak mempelajari statistik dari validation.
            median = train_num.median()
            train_num = train_num.fillna(median)
            valid_num = pd.to_numeric(valid_col, errors="coerce").fillna(median)

            if train_num.nunique() > n_bins:
                # NaiveBayes scratch bersifat kategorikal, jadi fitur numerik
                # kontinu diubah menjadi indeks bin kuantil yang dipelajari di train.
                discretizer = KBinsDiscretizer(
                    n_bins=n_bins, encode="ordinal", strategy="quantile"
                )
                with warnings.catch_warnings():
                    # Bila banyak nilai sama, sebagian batas kuantil dapat
                    # berulang dan sklearn mengurangi jumlah bin efektif.
                    warnings.filterwarnings("ignore", message="Bins whose width are too small")
                    train_codes[:, j] = discretizer.fit_transform(
                        train_num.to_numpy().reshape(-1, 1)
                    ).ravel().astype(np.int64)
                valid_codes[:, j] = discretizer.transform(
                    valid_num.to_numpy().reshape(-1, 1)
                ).ravel().astype(np.int64)
                representation[column] = "numerik kontinu -> bin kuantil"
            else:
                # Fitur angka dengan sedikit nilai unik langsung diperlakukan
                # sebagai kategori, bukan sebagai besaran kontinu.
                levels = sorted(train_num.unique().tolist())
                mapping = {value: code for code, value in enumerate(levels)}
                # Untuk angka dengan sedikit nilai, mapping memastikan bahwa
                # train dan validation memakai kode kategori yang konsisten.
                mode_code = mapping[train_num.mode().iloc[0]]
                train_codes[:, j] = train_num.map(mapping).to_numpy(dtype=np.int64)
                valid_codes[:, j] = valid_num.map(
                    # Level yang hanya muncul di validation tidak punya kode
                    # train; petakan ke modus train agar tetap menjadi integer valid.
                    lambda value: mapping.get(value, mode_code)
                ).to_numpy(dtype=np.int64)
                representation[column] = "numerik kardinalitas rendah -> kategori"
        else:
            # Untuk fitur string: isi missing dengan modus train, lalu petakan
            # setiap kategori ke integer yang dimengerti CategoricalNB.
            train_cat = train_col.astype("string")
            # String kosong diisi modus training. Level validation yang baru
            # juga dipetakan ke modus agar tidak membuat kode di luar kamus train.
            mode = train_cat.mode(dropna=True).iloc[0]
            train_cat = train_cat.fillna(mode)
            valid_cat = valid_col.astype("string").fillna(mode)
            levels = sorted(train_cat.unique().tolist())
            mapping = {value: code for code, value in enumerate(levels)}
            mode_code = mapping[mode]
            train_codes[:, j] = train_cat.map(mapping).to_numpy(dtype=np.int64)
            valid_codes[:, j] = valid_cat.map(
                lambda value: mapping.get(value, mode_code)
            ).to_numpy(dtype=np.int64)
            representation[column] = "kategorikal"

    return train_codes, valid_codes, features, representation


def _scratch_log_proba(model, X):
    """Hitung posterior scratch yang ternormalisasi dengan operasi log.

    Model scratch menyimpan hasil perkalian peluang. Mengalikan banyak angka
    kecil berisiko underflow; log mengubah perkalian menjadi penjumlahan.
    Setelah itu log-sum-exp sederhana mengembalikan probabilitas per kelas.
    """
    log_joint = np.empty((len(X), len(model.classes_)), dtype=float)
    for row_index, row in enumerate(X):
        for class_index in range(len(model.classes_)):
            score = np.log(model.class_probabilities_[class_index])
            for column, value in enumerate(row):
                probability = model.attribute_probabilities_[class_index][column].get(
                    value, 0.0
                )
                if probability == 0:
                    score = -np.inf
                    break
                score += np.log(probability)
            log_joint[row_index, class_index] = score

    # Jika semua kelas mendapat likelihood nol (gabungan kategori tidak pernah
    # muncul di train), posterior tak dapat dinormalisasi; gunakan prior kelas.
    invalid_rows = ~np.isfinite(log_joint).any(axis=1)
    # Kurangi nilai log terbesar per baris sebelum eksponensial (softmax stabil).
    row_max = np.max(log_joint, axis=1, keepdims=True)
    safe_max = np.where(invalid_rows[:, None], 0.0, row_max)
    probabilities = np.exp(log_joint - safe_max)
    probabilities[invalid_rows] = model.class_probabilities_
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def _categorical_sklearn_proba(model, X):
    """Ambil posterior ``CategoricalNB`` dan tangani baris berlikelihood nol.

    Dengan alpha=0, suatu baris dapat memiliki likelihood nol pada semua kelas.
    Scikit-learn lalu menghasilkan NaN saat menormalkan. Untuk kasus tersebut,
    gunakan prior kelas, sama seperti fallback pada skor scratch.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="divide by zero encountered in log")
        warnings.filterwarnings("ignore", message="invalid value encountered in subtract")
        probabilities = model.predict_proba(X)
    invalid_rows = ~np.isfinite(probabilities).all(axis=1)
    if invalid_rows.any():
        priors = model.class_count_ / model.class_count_.sum()
        probabilities[invalid_rows] = priors
    return probabilities


def _metric_row(name, y_true, classes, probabilities):
    # Probabilitas kelas positif dipakai untuk ROC-AUC; label keras dipakai
    # untuk metrik berbasis keputusan ambang maksimum posterior.
    predictions = classes[np.argmax(probabilities, axis=1)]
    # Untuk target phishing 0/1, ROC-AUC memakai peluang kelas 1. Pemilihan
    # label keras di bawah berasal dari kelas dengan posterior terbesar.
    positive_index = int(np.flatnonzero(classes == 1)[0]) if np.any(classes == 1) else 1
    return {
        "model": name,
        "roc_auc": roc_auc_score(y_true, probabilities[:, positive_index]),
        "accuracy": accuracy_score(y_true, predictions),
        "precision_macro": precision_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_true, predictions, average="macro", zero_division=0),
        # Urutan baris/kolom confusion matrix mengikuti urutan kelas model.
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=classes).tolist(),
        "predictions": predictions,
        "probabilities": probabilities,
    }


def compare_naive_bayes(
    train_df,
    valid_df,
    target="target",
    id_col="id",
    n_bins=10,
):
    """Fit scratch NB and sklearn CategoricalNB on the same split/features.

    Hasil berisi tabel metrik, tingkat kesepakatan prediksi, banyak fitur,
    jenis representasi fitur, dan skor probabilitas kedua model. Kedua model
    dilatih dan diuji pada matriks kategori yang sama. ``alpha=0`` membuat
    CategoricalNB memakai tabel likelihood tanpa Laplace smoothing, sehingga
    sebanding dengan frekuensi MLE di implementasi scratch.
    """
    # Kedua estimator menerima matriks kategori yang sama supaya perbandingan adil.
    X_train, X_valid, features, representation = _categorical_codes(
        train_df, valid_df, target=target, id_col=id_col, n_bins=n_bins
    )
    y_train = train_df[target].to_numpy()
    y_valid = valid_df[target].to_numpy()

    # alpha=0 meniadakan Laplace smoothing dan menyamakan tabel frekuensi
    # sklearn dengan estimasi maximum-likelihood pada implementasi scratch.
    scratch = NaiveBayes().fit(X_train, y_train)
    categorical_nb = CategoricalNB(alpha=0.0)
    with warnings.catch_warnings():
        # Zero counts intentionally correspond to zero likelihood (MLE, no smoothing).
        warnings.filterwarnings("ignore", message="divide by zero encountered in log")
        categorical_nb.fit(X_train, y_train)

    scratch_proba = _scratch_log_proba(scratch, X_valid)
    sklearn_proba = _categorical_sklearn_proba(categorical_nb, X_valid)
    scratch_row = _metric_row(
        "NaiveBayes scratch (MLE)", y_valid, scratch.classes_, scratch_proba
    )
    sklearn_row = _metric_row(
        "CategoricalNB scikit-learn (alpha=0)",
        y_valid,
        categorical_nb.classes_,
        sklearn_proba,
    )
    # Proporsi prediksi yang sama membantu mengecek kesesuaian implementasi.
    agreement = float(
        np.mean(scratch_row["predictions"] == sklearn_row["predictions"])
    )
    details = {
        "metrics": pd.DataFrame(
            [
                {k: v for k, v in scratch_row.items() if k not in {"predictions", "probabilities"}},
                {k: v for k, v in sklearn_row.items() if k not in {"predictions", "probabilities"}},
            ]
        ),
        "prediction_agreement": agreement,
        "feature_count": len(features),
        "feature_representation_counts": pd.Series(representation).value_counts().to_dict(),
        "features": features,
        "scratch_probabilities": scratch_proba,
        "sklearn_probabilities": sklearn_proba,
    }
    return details


def run_feature_selection_pca_experiments(
    train_df,
    valid_df,
    target="target",
    id_col="id",
    n_bins=10,
    random_state=42,
    n_splits=5,
):
    """Compare MI top-k categorical NB and numeric-only PCA + GaussianNB.

    MI ranking and all imputers, binning boundaries, scalers, and PCA bases are
    fit on training rows only. k is selected by stratified CV on train using
    ROC-AUC, then each k is reported once on the untouched validation split.
    """
    y_train = train_df[target].to_numpy()
    y_valid = valid_df[target].to_numpy()
    X_train, X_valid, features, _ = _categorical_codes(
        train_df, valid_df, target=target, id_col=id_col, n_bins=n_bins
    )
    # Mutual information mengukur asosiasi tiap fitur dengan target; ini
    # dipakai untuk mengurutkan fitur sebelum memilih top-k.
    # Karena fitur sudah berupa kode kategori, seluruh kolom ditandai diskret.
    mi = mutual_info_classif(
        X_train,
        y_train,
        discrete_features=True,
        random_state=random_state,
    )
    order = np.argsort(-mi, kind="stable")
    mi_scores = pd.DataFrame(
        [(features[i], float(mi[i])) for i in order],
        columns=["feature", "mutual_information"],
    )
    top10 = mi_scores.head(10).copy()
    # Kandidat subset sesuai eksperimen: top-5, top-10, top-20, dan semua fitur.
    k_values = [min(k, len(features)) for k in (5, 10, 20)] + [len(features)]

    # Pilih k menggunakan CV di train. Encoding dan MI dihitung ulang di setiap
    # fold agar baris fold-valid tidak ikut menentukan bin atau ranking fitur.
    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    # Simpan hasil tiap k untuk memilih subset berdasarkan performa rata-rata,
    # bukan berdasarkan holdout validation.
    cv_rows = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="divide by zero encountered in log")
        for k in k_values:
            fold_aucs = []
            fold_accuracies = []
            for fit_idx, score_idx in cv.split(train_df, y_train):
                # fit_idx melatih preprocessing, MI, dan classifier; score_idx
                # hanya mengukur fold. Dengan demikian fold validation tidak
                # bocor ke ranking fitur atau batas bin.
                fold_train = train_df.iloc[fit_idx]
                fold_valid = train_df.iloc[score_idx]
                X_fit, X_score, fold_features, _ = _categorical_codes(
                    fold_train,
                    fold_valid,
                    target=target,
                    id_col=id_col,
                    n_bins=n_bins,
                )
                fold_y_fit = fold_train[target].to_numpy()
                fold_y_score = fold_valid[target].to_numpy()
                fold_mi = mutual_info_classif(
                    X_fit,
                    fold_y_fit,
                    discrete_features=True,
                    random_state=random_state,
                )
                # Stable sort membuat urutan fitur dengan skor MI seri deterministik.
                fold_order = np.argsort(-fold_mi, kind="stable")[:k]
                model = CategoricalNB(alpha=0.0).fit(X_fit[:, fold_order], fold_y_fit)
                probabilities = _categorical_sklearn_proba(model, X_score[:, fold_order])
                # Simpan AUC dan accuracy setiap fold untuk dihitung mean/std.
                positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
                fold_aucs.append(roc_auc_score(fold_y_score, probabilities[:, positive_index]))
                fold_accuracies.append(
                    accuracy_score(fold_y_score, model.classes_[probabilities.argmax(axis=1)])
                )
            cv_rows.append(
                {
                    "k": "all" if k == len(features) else k,
                    "n_features": k,
                    "cv_roc_auc_mean": float(np.mean(fold_aucs)),
                    "cv_roc_auc_std": float(np.std(fold_aucs, ddof=1)),
                    "cv_accuracy_mean": float(np.mean(fold_accuracies)),
                }
            )

        # Evaluasi setiap nilai k pada holdout yang sama. Ranking MI tetap berasal
        # dari train penuh; skor validation tidak dipakai untuk memilih k.
        # Log-space menghindari underflow saat mengalikan banyak probabilitas.
        validation_rows = []
        for k in k_values:
            selected = order[:k]
            scratch = NaiveBayes().fit(X_train[:, selected], y_train)
            scratch_proba = _scratch_log_proba(scratch, X_valid[:, selected])
            validation_rows.append(
                _metric_row(
                    f"NaiveBayes scratch (MI top-{k if k < len(features) else 'all'})",
                    y_valid,
                    scratch.classes_,
                    scratch_proba,
                )
            )
            sklearn_nb = CategoricalNB(alpha=0.0).fit(X_train[:, selected], y_train)
            sklearn_proba = _categorical_sklearn_proba(sklearn_nb, X_valid[:, selected])
            validation_rows.append(
                _metric_row(
                    f"CategoricalNB sklearn (MI top-{k if k < len(features) else 'all'})",
                    y_valid,
                    sklearn_nb.classes_,
                    sklearn_proba,
                )
            )

        # PCA: gunakan fitur numerik kontinu, bukan target/ID atau fitur kategori.
        # Median, StandardScaler, basis PCA, dan GaussianNB dipelajari dari train.
        # Untuk eksperimen PCA, ikuti aturan kardinalitas tugas: kolom numerik
        # dengan >10 nilai unik diperlakukan sebagai numerik, sedangkan kolom
        # ber-kardinalitas rendah dianggap kandidat kategori. Ambang ini aturan
        # praktis, bukan jaminan bahwa setiap fitur terpilih benar-benar kontinu.
        numeric_features = []
        X_num_train = []
        X_num_valid = []
        for column in train_df.columns:
            if column in {target, id_col}:
                continue
            tr = pd.to_numeric(train_df[column], errors="coerce")
            if tr.notna().sum() != train_df[column].notna().sum() or not train_df[column].notna().any():
                continue
            median = tr.median()
            tr = tr.fillna(median)
            if tr.nunique() > 10:
                va = pd.to_numeric(valid_df[column], errors="coerce").fillna(median)
                numeric_features.append(column)
                X_num_train.append(tr.to_numpy(dtype=float))
                X_num_valid.append(va.to_numpy(dtype=float))
        if not numeric_features:
            raise ValueError("Tidak ditemukan fitur numerik kontinu untuk PCA")
        X_num_train = np.column_stack(X_num_train)
        X_num_valid = np.column_stack(X_num_valid)
        pca_rows = []
        pca_models = {}
        # Baseline tanpa PCA dibandingkan dengan reduksi yang mempertahankan
        # 90% dan 95% varians kumulatif.
        for threshold in (None, 0.90, 0.95):
            # None adalah baseline tanpa PCA; dua threshold lainnya meminta PCA
            # mempertahankan proporsi varians kumulatif tersebut.
            steps = [SimpleImputer(strategy="median"), StandardScaler()]
            if threshold is not None:
                steps.append(PCA(n_components=threshold, svd_solver="full"))
            steps.append(GaussianNB())
            model = make_pipeline(*steps).fit(X_num_train, y_train)
            probabilities = model.predict_proba(X_num_valid)
            label = "GaussianNB numeric baseline" if threshold is None else f"GaussianNB + PCA {threshold:.0%}"
            pca_rows.append(_metric_row(label, y_valid, model.classes_, probabilities))
            pca_models[label] = model

    # Tetapkan k terbaik berdasarkan rata-rata ROC-AUC CV, bukan hasil validation.
    cv_results = pd.DataFrame(cv_rows)
    # Pilih k dengan rata-rata ROC-AUC CV tertinggi. Validation tetap menjadi
    # evaluasi akhir dan tidak ikut menentukan pilihan k.
    best_cv_idx = int(cv_results["cv_roc_auc_mean"].to_numpy().argmax())
    best_k = k_values[best_cv_idx]
    validation_results = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key not in {"predictions", "probabilities"}}
            for row in validation_rows
        ]
    )
    pca_results = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key not in {"predictions", "probabilities"}}
            for row in pca_rows
        ]
    )
    return {
        "mi_top10": top10,
        "mi_scores": mi_scores,
        "cv_results": cv_results,
        "best_k": "all" if best_k == len(features) else best_k,
        "validation_results": validation_results,
        "pca_results": pca_results,
        "pca_component_counts": {
            label: int(model.named_steps["pca"].n_components_)
            for label, model in pca_models.items()
            if "pca" in model.named_steps
        },
        "pca_numeric_features": numeric_features,
        "feature_count": len(features),
    }
