# IF3070_G02_KyanHydrogen

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial (Supervised Learning) T.A. 2026/2027.

Kasus: **Klasifikasi Phishing** (Kaggle Klasifikasi) dan **Regresi Rating Pemain Sepak Bola** (Kaggle Regresi).

## Struktur Repository

```
src/         source code (base.py, preprocessing.py, implementasi model from scratch)
notebooks/   EDA dan notebook utama
docs/        laporan PDF
output/      hasil run algoritma
data/        dataset Kaggle (tidak di-commit, lihat .gitignore)
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Unduh `train.csv`, `test.csv`, dan `sample_submission.csv` dari kompetisi Kaggle Klasifikasi Phishing, lalu taruh ketiganya langsung di folder `data/`.

## Cara Run

Pipeline preprocessing (klasifikasi):

```python
from src.preprocessing import prepare
X_train, y_train, X_val, y_val, X_test, test_ids, prep = prepare("data/train.csv", "data/test.csv")
```

- Split train/val dilakukan paling awal (`stratify=y`, `random_state=42`).
- Semua statistik (median, mean, std, threshold skew) dihitung hanya dari train.
- Test tidak pernah dipakai untuk fit.

EDA: buka `notebooks/01_eda_preprocessing.ipynb` lalu **Run All**.

Eksperimen dan submission regresi rating pemain:

```bash
python -m src.run_regression --data-dir data/regression
```

Letakkan `train.csv`, `test.csv`, dan `sample_submission.csv` di folder tersebut. Script membandingkan kandidat pada validation split, lalu memilih satu Linear Regression from scratch (linear atau dengan feature engineering polinomial) dengan RMSE validasi terbaik dan melatihnya ulang menggunakan seluruh data train. Model scikit-learn dan ensemble hanya digunakan sebagai pembanding; keduanya tidak digunakan untuk submission. Hasil single-model disimpan di `output/submission_regression.csv`.

Kontrak model: semua model mewarisi `src.base.BaseModel` (`fit`, `predict`, `predict_proba`, `save`, `load`).

Tes dasar: `python tests/test_base.py` dan `python tests/test_regression.py`

Submission Kaggle klasifikasi: metrik **ROC AUC**, kolom `target` berisi **probabilitas** kelas 1 (bukan label 0/1). Karena itu setiap model klasifikasi wajib mengimplementasikan `predict_proba`.

```python
from src.submission import make_submission, check_against_sample
sub = make_submission(model, X_test, test_ids)   # -> output/submission.csv
check_against_sample(sub)
```

## Model

| Model | Implementasi |
|---|---|
| Decision Tree (CART) | from scratch + scikit-learn |
| KNN | from scratch + scikit-learn |
| Naive Bayes | from scratch + scikit-learn |
| Linear Regression (L1/L2) | from scratch + scikit-learn |

## Pembagian Tugas

| Anggota | NIM | Peran | Tugas |
|---|---|---|---|
| Kyan Saktya Diraya | 18224105 | Leader & Data Engineer | Setup repo, kontrak `src/`, EDA & preprocessing klasifikasi, save/load, integrasi notebook, laporan & release |
| Daysta | 11523033 | DTL Specialist | Decision Tree (CART) from scratch + visualisasi tree top-N + komparasi sklearn |
| Andreas Saputra Tambun | 18224110 | KNN Specialist | KNN & Weighted Manhattan KNN from scratch + komparasi sklearn, tuning Kaggle |
| Luthfi Al Pasha | 18224039 | Naive Bayes Specialist | Naive Bayes from scratch + komparasi sklearn, feature selection/PCA, visualisasi graf |
| Muhammad Fariz Difa'urrahman | 18224028 | Regression Specialist | EDA & preprocessing regresi, Linear Regression from scratch (GD, L1 & L2) + komparasi sklearn |

## Catatan

Referensi, pustaka eksternal, dan adaptasi algoritma dicantumkan di komentar kode dan di laporan.
