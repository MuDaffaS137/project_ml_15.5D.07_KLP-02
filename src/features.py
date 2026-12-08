"""
src/features.py
---------------
Konfigurasi fitur TF-IDF dan pembuat pipeline (TF-IDF + model).
Vectorizer ada DI DALAM Pipeline sehingga vocabulary/IDF hanya dipelajari dari
data latih (pada CV: hanya dari fold latih) -> tidak ada kebocoran.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# ======================= KONFIGURASI =======================
MAX_FEATURES  = 50000
MAIN_TEXT     = "text_advanced"              # pipeline utama (sesuai protokol jurnal acuan)
TOKEN_PATTERN = r"(?u)\b\w[\w']*\b"          # menjaga "don't", "isn't" sebagai satu token
# ===========================================================


def make_vectorizer(ngram=(1, 1)) -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=False, token_pattern=TOKEN_PATTERN,
                           max_features=MAX_FEATURES, ngram_range=ngram, sublinear_tf=True)


def make_pipe(model, ngram=(1, 1)) -> Pipeline:
    """Pipeline TF-IDF -> model (step bernama 'tfidf' dan 'model')."""
    return Pipeline([("tfidf", make_vectorizer(ngram)), ("model", model)])


def get_xy(df, text_col: str = MAIN_TEXT):
    """Ambil (teks, label) dari DataFrame hasil preprocessing."""
    return df[text_col], df["label"].to_numpy()
