"""
src/train.py
------------
Tuning hyperparameter (GridSearchCV 5-fold, skor F1, HANYA data latih) dan
pelatihan model default & tuned untuk MNB dan Logistic Regression.

Jalankan (setelah `python -m src.data`):
    python -m src.train
Output: models/*.joblib, models/best_params.json
"""
import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

from src.data import MODELS_DIR, SEED, ensure_dirs, load_processed
from src.features import get_xy, make_pipe

# ======================= KONFIGURASI =======================
CV_SPLITS   = 5                                   # CV untuk tuning/ablation (data latih)
GRID_MNB    = {"model__alpha": [0.1, 0.5, 1.0, 2.0]}
GRID_LR     = {"model__C": [0.25, 0.5, 1, 2, 4]}
LR_MAX_ITER = 1000
# ===========================================================


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)


def make_mnb(alpha=1.0) -> MultinomialNB:
    return MultinomialNB(alpha=alpha)


def make_lr(C=1.0) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=LR_MAX_ITER, random_state=SEED)


def tune(X_train, y_train):
    """Grid search MNB (alpha) & LR (C). Return (grid_mnb, grid_lr) yang sudah refit."""
    cv = make_cv()
    grid_mnb = GridSearchCV(make_pipe(make_mnb()), GRID_MNB, scoring="f1", cv=cv,
                            n_jobs=-1, refit=True, return_train_score=True)
    grid_lr = GridSearchCV(make_pipe(make_lr()), GRID_LR, scoring="f1", cv=cv,
                           n_jobs=-1, refit=True, return_train_score=True)
    grid_mnb.fit(X_train, y_train)
    grid_lr.fit(X_train, y_train)
    print(f"Terbaik MNB: alpha={grid_mnb.best_params_['model__alpha']} | CV F1={grid_mnb.best_score_:.4f}")
    print(f"Terbaik LR : C={grid_lr.best_params_['model__C']} | CV F1={grid_lr.best_score_:.4f}")
    return grid_mnb, grid_lr


def train_default(X_train, y_train):
    """Model default (alpha=1, C=1) sebagai pembanding terhadap model tuned."""
    mnb = make_pipe(make_mnb(1.0)).fit(X_train, y_train)
    lr = make_pipe(make_lr(1.0)).fit(X_train, y_train)
    return mnb, lr


def save_models(grid_mnb, grid_lr, mnb_default, lr_default):
    ensure_dirs()
    joblib.dump(grid_mnb, MODELS_DIR / "grid_mnb.joblib")
    joblib.dump(grid_lr, MODELS_DIR / "grid_lr.joblib")
    joblib.dump(grid_mnb.best_estimator_, MODELS_DIR / "mnb_tuned.joblib")
    joblib.dump(grid_lr.best_estimator_, MODELS_DIR / "lr_tuned.joblib")
    joblib.dump(mnb_default, MODELS_DIR / "mnb_default.joblib")
    joblib.dump(lr_default, MODELS_DIR / "lr_default.joblib")
    params = {"best_alpha": grid_mnb.best_params_["model__alpha"],
              "best_C": grid_lr.best_params_["model__C"],
              "cv_f1_mnb": float(grid_mnb.best_score_), "cv_f1_lr": float(grid_lr.best_score_)}
    (MODELS_DIR / "best_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return params


def load_models():
    """Muat semua model & grid hasil train. Return dict."""
    names = ["grid_mnb", "grid_lr", "mnb_tuned", "lr_tuned", "mnb_default", "lr_default"]
    try:
        out = {n: joblib.load(MODELS_DIR / f"{n}.joblib") for n in names}
    except FileNotFoundError as e:
        raise FileNotFoundError("Model belum ada. Jalankan dulu: python -m src.train") from e
    out["params"] = json.loads((MODELS_DIR / "best_params.json").read_text(encoding="utf-8"))
    return out


def main():
    train, _ = load_processed()
    X_train, y_train = get_xy(train)
    grid_mnb, grid_lr = tune(X_train, y_train)
    mnb_default, lr_default = train_default(X_train, y_train)
    params = save_models(grid_mnb, grid_lr, mnb_default, lr_default)
    print(f"\nModel tersimpan di {MODELS_DIR} | {params}")


if __name__ == "__main__":
    main()
