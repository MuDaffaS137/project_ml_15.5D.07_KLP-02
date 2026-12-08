# Analisis Komparatif MNB vs Logistic Regression pada Sentimen IMDb (TF-IDF)

Validasi lengkap RQ1–RQ5 untuk *Comparative Analysis of Multinomial Naive Bayes and Logistic
Regression for IMDb Movie Review Sentiment Classification Using TF-IDF*
(acuan: Ulya et al., 2025, CAUCHY 10(2), 821–834).

## Struktur folder

```
project-ml/
├── data/
│   ├── raw/          # data asli (IMDB Dataset.csv)
│   └── processed/    # train.csv, test.csv, meta.json (hasil preprocessing)
├── notebooks/        # notebook eksplorasi & eksperimen (versi awal)
├── src/
│   ├── data.py       # load, validasi, preprocessing, split 70:30 + uji leakage
│   ├── features.py   # konfigurasi TF-IDF & pipeline
│   ├── train.py      # tuning (GridSearchCV) & pelatihan model
│   └── evaluate.py   # sanity check, RQ1–RQ5, ringkasan, ekspor ZIP
├── models/           # model tersimpan (.joblib) + best_params.json
├── reports/          # tabel (tables/) dan grafik (figures/)
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
pip install -r requirements.txt

# 1. Letakkan IMDB Dataset.csv (atau ZIP berisi CSV) di data/raw/

# 2. Jalankan dari root project, berurutan:
python -m src.data       # validasi + preprocessing + split  -> data/processed/
python -m src.train      # tuning & training                 -> models/
python -m src.evaluate   # RQ1–RQ5                           -> reports/

# Atau sekaligus (data -> train, tambahkan --all untuk evaluasi):
python run_pipeline.py
```

Resource NLTK (`stopwords`, `wordnet`, `omw-1.4`) diunduh otomatis pada saat pertama dijalankan
(perlu internet).

## Pembagian tugas modul

| Modul | Isi (bagian notebook) |
|---|---|
| `data.py` | 2–5: load, validasi kualitas, preprocessing minimal vs lanjutan (negasi dipertahankan), split + leakage test |
| `features.py` | TF-IDF (`max_features=50000`, `sublinear_tf`, token pattern menjaga apostrof) dan `make_pipe` |
| `train.py` | 7: grid search α (MNB) dan C (LR), 5-fold CV skor F1 hanya pada data latih |
| `evaluate.py` | 6, 8–14: sanity check, RQ1 (metrik, ROC/PR/kalibrasi, McNemar, bootstrap), RQ2 (FP/FN, panjang, negasi), RQ3 (preprocessing, n-gram), RQ4 (sensitivitas, Repeated Stratified CV, Nadeau–Bengio), RQ5 (waktu & throughput), ringkasan otomatis |

## Prinsip

- Duplikat dibuang **sebelum** split; vocabulary TF-IDF hanya dari data latih (vectorizer di dalam `Pipeline`).
- **Test set hanya untuk evaluasi akhir**; semua pemilihan (hyperparameter, preprocessing, n-gram) lewat CV pada data latih.
- Seed tetap (`SEED = 42`) di `src/data.py`.

## Konfigurasi

| Parameter | Lokasi |
|---|---|
| `SEED`, `TEST_SIZE` | `src/data.py` |
| `MAX_FEATURES`, `TOKEN_PATTERN`, `MAIN_TEXT` | `src/features.py` |
| `CV_SPLITS`, grid α dan C | `src/train.py` |
| `RQ4_REPEATS`, `N_BOOT`, `TIMING_REPEATS` | `src/evaluate.py` |

Folder `reports/` sudah berisi hasil dari notebook (`hasil_validasi_IMDb_RQ1-RQ5_Journal.zip`);
menjalankan `python -m src.evaluate` akan menimpanya dengan hasil dari pipeline `.py`.
