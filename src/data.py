"""
src/data.py
-----------
Pemuatan data mentah, validasi kualitas, preprocessing (minimal vs lanjutan),
dan split train/test 70:30 stratified + uji kebocoran (leakage).

Jalankan dari root project:
    python -m src.data
Input : data/raw/IMDB Dataset.csv (atau ZIP berisi CSV)
Output: data/processed/{train,test}.csv, data/processed/meta.json,
        reports/tables/00_*.csv, reports/figures/dataset_distribusi.png
"""
import html
import io
import json
import re
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # tanpa GUI, aman dijalankan di server
import matplotlib.pyplot as plt
import pandas as pd
import nltk
from sklearn.model_selection import train_test_split

# ======================= KONFIGURASI =======================
ROOT          = Path(__file__).resolve().parents[1]
RAW_DIR       = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR    = ROOT / "models"
REPORTS_DIR   = ROOT / "reports"
FIG_DIR       = REPORTS_DIR / "figures"
TABLE_DIR     = REPORTS_DIR / "tables"

SEED      = 42
TEST_SIZE = 0.30
# ===========================================================

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


# --------------------------------------------------------------------------
# Utilitas simpan hasil (dipakai juga oleh train.py & evaluate.py)
# --------------------------------------------------------------------------
def ensure_dirs():
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    ensure_dirs()
    path = TABLE_DIR / name
    df.to_csv(path, index=index)
    return path


def save_fig(name: str) -> Path:
    ensure_dirs()
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close("all")
    print(f"  [gambar] {path.relative_to(ROOT)}")
    return path


# --------------------------------------------------------------------------
# 1. Load data mentah
# --------------------------------------------------------------------------
def load_raw(raw_dir: Path = RAW_DIR):
    """Cari CSV (atau ZIP berisi CSV) di data/raw yang punya kolom review & sentiment."""
    candidates = []
    for p in sorted(raw_dir.glob("*.csv")):
        candidates.append((p.name, p.read_bytes()))
    for p in sorted(raw_dir.glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            for m in z.namelist():
                if m.lower().endswith(".csv") and not m.startswith("__MACOSX/"):
                    candidates.append((m, z.read(m)))
    if not candidates:
        raise FileNotFoundError(
            f"Tidak ada CSV/ZIP di {raw_dir}. Letakkan 'IMDB Dataset.csv' di folder data/raw/.")

    for name, content in candidates:
        head = pd.read_csv(io.BytesIO(content), nrows=5)
        head.columns = head.columns.astype(str).str.strip().str.lower()
        if {"review", "sentiment"}.issubset(head.columns):
            df = pd.read_csv(io.BytesIO(content))
            df.columns = df.columns.astype(str).str.strip().str.lower()
            print(f"File terpilih: {name} | ukuran: {df.shape}")
            return df, name
    raise ValueError("Tidak ada CSV dengan kolom 'review' dan 'sentiment'.")


# --------------------------------------------------------------------------
# 2. Validasi kualitas data
# --------------------------------------------------------------------------
def _status(ok, warn=False):
    return "PASS" if ok else ("WARNING" if warn else "FAIL")


def validate_and_clean(df: pd.DataFrame):
    """Bersihkan data & buat laporan validasi. Return (data, validation_report, n_dup)."""
    raw_rows = len(df)
    raw_missing_review = int(df["review"].isna().sum())
    raw_missing_sent = int(df["sentiment"].isna().sum())

    data = df[["review", "sentiment"]].copy()
    data["sentiment"] = data["sentiment"].astype("string").str.lower().str.strip()
    invalid_labels = sorted(set(data["sentiment"].dropna().astype(str)) - {"positive", "negative"})

    data = data.dropna(subset=["review", "sentiment"])
    data = data[data["sentiment"].isin(["positive", "negative"])].copy()
    data["review"] = data["review"].astype(str)

    n_dup = int(data["review"].duplicated(keep="first").sum())
    n_conflict = int(data.groupby("review")["sentiment"].nunique().gt(1).sum())

    # Hapus duplikat persis SEBELUM split agar tidak ada review sama di train & test
    data = data.drop_duplicates(subset="review", keep="first").reset_index(drop=True)
    data["label"] = data["sentiment"].map({"negative": 0, "positive": 1}).astype(int)
    data["n_words_raw"] = data["review"].str.split().str.len()
    has_html = int(data["review"].str.contains(r"<[^>]+>", regex=True).sum())

    report = pd.DataFrame([
        {"Check": "Baris pada CSV", "Value": raw_rows, "Status": "INFO"},
        {"Check": "Review kosong (raw)", "Value": raw_missing_review, "Status": _status(raw_missing_review == 0, True)},
        {"Check": "Sentiment kosong (raw)", "Value": raw_missing_sent, "Status": _status(raw_missing_sent == 0, True)},
        {"Check": "Label tidak valid", "Value": len(invalid_labels), "Status": _status(len(invalid_labels) == 0, True)},
        {"Check": "Duplikat persis dibuang", "Value": n_dup, "Status": "INFO"},
        {"Check": "Review identik berlabel konflik", "Value": n_conflict, "Status": _status(n_conflict == 0, True)},
        {"Check": "Baris setelah deduplikasi", "Value": len(data), "Status": "INFO"},
        {"Check": "Duplikat tersisa", "Value": int(data["review"].duplicated().sum()),
         "Status": _status(data["review"].duplicated().sum() == 0)},
        {"Check": "Selisih kelas (|pos-neg|)",
         "Value": int(abs((data.label == 1).sum() - (data.label == 0).sum())), "Status": "INFO"},
        {"Check": "Review mengandung tag HTML", "Value": has_html, "Status": "INFO"},
        {"Check": "Median panjang review (kata)", "Value": float(data["n_words_raw"].median()), "Status": "INFO"},
        {"Check": "Review < 5 kata", "Value": int((data["n_words_raw"] < 5).sum()),
         "Status": _status((data["n_words_raw"] < 5).sum() == 0, True)},
    ])
    assert len(data) > 0 and data["label"].nunique() == 2, "Dataset kosong / satu kelas"
    return data, report, n_dup


def plot_distribution(data: pd.DataFrame):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    data["sentiment"].value_counts().plot(kind="bar", ax=ax[0], color=["#c0504d", "#4f8f3a"])
    ax[0].set_title("Distribusi label (setelah deduplikasi)")
    ax[0].set_xlabel("")
    ax[0].tick_params(axis="x", rotation=0)
    for lab, g in data.groupby("sentiment"):
        ax[1].hist(g["n_words_raw"].clip(upper=1200), bins=50, alpha=0.5, label=lab)
    ax[1].set_title("Panjang review (kata, dipotong 1200)")
    ax[1].legend()
    save_fig("dataset_distribusi.png")


# --------------------------------------------------------------------------
# 3. Preprocessing minimal vs lanjutan (semua bentuk negasi dipertahankan)
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _nlp_resources():
    for res in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(res, quiet=True)
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    base = set(stopwords.words("english"))
    negations = {w for w in base if w.endswith("n't")} | {"no", "nor", "not"}
    return base - negations, negations, WordNetLemmatizer()


def get_negations() -> set:
    return _nlp_resources()[1]


@lru_cache(maxsize=None)
def _lemma(w: str) -> str:
    return _nlp_resources()[2].lemmatize(w)


TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_ALPHA_RE = re.compile(r"[^a-z'\s]")


def minimal_preprocessing(text) -> str:
    text = html.unescape(str(text))
    text = TAG_RE.sub(" ", text)
    text = text.replace("\u2019", "'").lower()
    return re.sub(r"\s+", " ", text).strip()


def advanced_preprocessing(text) -> str:
    stop_words = _nlp_resources()[0]
    text = URL_RE.sub(" ", minimal_preprocessing(text))
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = (t.strip("'") for t in text.split())
    return " ".join(_lemma(t) for t in tokens if len(t) > 1 and t not in stop_words)


def add_text_columns(data: pd.DataFrame) -> pd.DataFrame:
    stop_words, negations, _ = _nlp_resources()
    print(f"Stopword dipakai: {len(stop_words)} | negasi dipertahankan: {len(negations)}")
    t0 = time.perf_counter()
    data = data.copy()
    data["text_minimal"] = data["review"].map(minimal_preprocessing)
    data["text_advanced"] = data["review"].map(advanced_preprocessing)
    print(f"Preprocessing selesai dalam {time.perf_counter() - t0:.1f} s")
    print("Review kosong setelah preprocessing lanjutan:",
          int((data["text_advanced"].str.len() == 0).sum()))
    assert data["text_minimal"].str.contains("<br").sum() == 0, "Tag HTML masih tersisa"
    return data


# --------------------------------------------------------------------------
# 4. Split 70:30 stratified + uji kebocoran
# --------------------------------------------------------------------------
def split_data(data: pd.DataFrame):
    train_idx, test_idx = train_test_split(
        data.index, test_size=TEST_SIZE, stratify=data["label"], random_state=SEED)
    train, test = data.loc[train_idx].copy(), data.loc[test_idx].copy()

    overlap_raw = len(set(train["review"]) & set(test["review"]))
    overlap_adv = len(set(train["text_advanced"]) & set(test["text_advanced"]))
    assert len(train) + len(test) == len(data)
    assert overlap_raw == 0, "LEAKAGE: review identik di train dan test"

    split_report = pd.DataFrame([
        {"Split": "Train", "Rows": len(train), "Negative": int((train.label == 0).sum()), "Positive": int((train.label == 1).sum())},
        {"Split": "Test", "Rows": len(test), "Negative": int((test.label == 0).sum()), "Positive": int((test.label == 1).sum())},
    ])
    print(split_report.to_string(index=False))
    print(f"PASS  review identik train∩test (raw)    : {overlap_raw}")
    print(f"INFO  teks identik setelah preprocessing : {overlap_adv} (near-duplicate; catat sebagai keterbatasan bila > 0)")
    print(f"PASS  proporsi positif train={train.label.mean():.4f} test={test.label.mean():.4f}")
    return train, test, split_report


# --------------------------------------------------------------------------
# 5. Simpan / muat data hasil preprocessing
# --------------------------------------------------------------------------
def load_processed():
    """Muat data/processed/train.csv & test.csv (hasil `python -m src.data`)."""
    tr_path, te_path = PROCESSED_DIR / "train.csv", PROCESSED_DIR / "test.csv"
    if not (tr_path.exists() and te_path.exists()):
        raise FileNotFoundError("Data processed belum ada. Jalankan dulu: python -m src.data")
    train, test = pd.read_csv(tr_path), pd.read_csv(te_path)
    for df in (train, test):
        for c in ("text_minimal", "text_advanced"):
            df[c] = df[c].fillna("")
    return train, test


def load_meta() -> dict:
    return json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))


def main():
    ensure_dirs()
    df, chosen = load_raw()
    data, validation_report, n_dup = validate_and_clean(df)
    print(validation_report.to_string(index=False))
    save_table(validation_report, "00_validasi_dataset.csv")
    plot_distribution(data)

    data = add_text_columns(data)
    train, test, split_report = split_data(data)
    save_table(split_report, "00_distribusi_split.csv")

    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    meta = {"source_file": chosen, "n_unique_reviews": len(data), "n_dup_removed": n_dup,
            "n_train": len(train), "n_test": len(test), "seed": SEED, "test_size": TEST_SIZE}
    (PROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSelesai -> {PROCESSED_DIR.relative_to(ROOT)}/train.csv & test.csv")


if __name__ == "__main__":
    main()
