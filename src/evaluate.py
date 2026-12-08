"""
src/evaluate.py
---------------
Evaluasi & validasi lengkap MNB vs Logistic Regression (TF-IDF) pada IMDb 50K:
sanity check, RQ1 (performa + uji signifikansi), RQ2 (pola kesalahan),
RQ3 (preprocessing & n-gram), RQ4 (sensitivitas & stabilitas), RQ5 (efisiensi),
ringkasan otomatis, dan ekspor ZIP.

Prinsip: test set hanya dipakai untuk evaluasi akhir; pemilihan hyperparameter,
preprocessing, dan n-gram dilakukan lewat CV pada data latih.

Jalankan (setelah src.data dan src.train):
    python -m src.evaluate
Output: reports/tables/*.csv, reports/figures/*.png, reports/hasil_validasi_IMDb_RQ1-RQ5.zip
"""
import datetime
import platform
import re
import time
import warnings
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest, wilcoxon, t as t_dist
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src.data import (FIG_DIR, REPORTS_DIR, TABLE_DIR, SEED, TEST_SIZE, ensure_dirs,
                      get_negations, load_meta, load_processed, save_fig, save_table)
from src.features import MAIN_TEXT, MAX_FEATURES, TOKEN_PATTERN, get_xy, make_pipe, make_vectorizer
from src.train import CV_SPLITS, load_models, make_cv, make_lr, make_mnb

warnings.filterwarnings("ignore")

# ======================= KONFIGURASI =======================
RQ4_REPEATS    = 3        # Repeated Stratified 5-fold => 15 skor per model
N_BOOT         = 2000     # bootstrap test set
TIMING_REPEATS = 5        # pengulangan pengukuran waktu RQ5
# ===========================================================

TABLES = {}               # nama file -> DataFrame (untuk ekspor ZIP)


def _store(name: str, df: pd.DataFrame):
    TABLES[name] = df
    save_table(df, name)


# --------------------------------------------------------------------------
# Helper metrik
# --------------------------------------------------------------------------
def metric_row(name, y, pred, proba):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Model": name, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0), "F1-score": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, proba), "PR-AUC": average_precision_score(y, proba),
        "Brier": brier_score_loss(y, proba),
    }


def fast_f1(y, p):
    tp = np.sum((y == 1) & (p == 1)); fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


# --------------------------------------------------------------------------
# Sanity check: leakage vocabulary, dummy baseline, label-shuffle
# --------------------------------------------------------------------------
def sanity_checks(X_train, y_train, X_test, y_test):
    print("\n[Sanity check]")
    # vocabulary TF-IDF hanya dari data latih
    probe = make_pipe(make_mnb()).fit(X_train, y_train)
    vocab = set(probe.named_steps["tfidf"].vocabulary_)
    train_tokens = set(" ".join(X_train).split())
    test_only = {w for w in " ".join(X_test).split() if w not in train_tokens}
    leaked = [w for w in test_only if w in vocab]
    assert not leaked, f"LEAKAGE: vocabulary memuat kata khusus test: {leaked[:5]}"
    print(f"PASS  vocabulary TF-IDF bebas kata khusus-test ({len(test_only)} kata unik hanya di test, 0 masuk vocabulary)")

    rng = np.random.default_rng(SEED)
    dummy = make_pipe(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    acc_dummy = accuracy_score(y_test, dummy.predict(X_test))
    lr_shuf = make_pipe(make_lr()).fit(X_train, rng.permutation(y_train))
    acc_shuf = accuracy_score(y_test, lr_shuf.predict(X_test))
    auc_shuf = roc_auc_score(y_test, lr_shuf.predict_proba(X_test)[:, 1])

    sanity = pd.DataFrame([
        {"Check": "Dummy (kelas mayoritas) accuracy", "Value": acc_dummy, "Harapan": "≈ 0.50"},
        {"Check": "LR label diacak: accuracy", "Value": acc_shuf, "Harapan": "≈ 0.50 (dalam ±4 galat baku)"},
        {"Check": "LR label diacak: ROC-AUC", "Value": auc_shuf, "Harapan": "≈ 0.50 (dalam ±4 galat baku)"},
    ])
    print(sanity.round(4).to_string(index=False))
    tol = max(0.03, 4 * np.sqrt(0.25 / len(y_test)))
    assert abs(acc_shuf - 0.5) < tol and abs(auc_shuf - 0.5) < tol, \
        "Model dengan label acak terlalu bagus -> curiga ada kebocoran!"
    print("PASS: model dengan label acak ≈ tebakan. Tidak ada indikasi kebocoran label/teks.")
    _store("00_sanity_check.csv", sanity)
    return sanity


# --------------------------------------------------------------------------
# RQ1 — Performa komparatif + uji signifikansi
# --------------------------------------------------------------------------
def rq1(models, X_test, y_test):
    print("\n[RQ1] Performa komparatif")
    a, C = models["params"]["best_alpha"], models["params"]["best_C"]
    nm_mnb, nm_lr = f"MNB (tuned, alpha={a})", f"LR (tuned, C={C})"
    final = {
        "MNB (default, alpha=1)": models["mnb_default"], nm_mnb: models["mnb_tuned"],
        "LR (default, C=1)": models["lr_default"], nm_lr: models["lr_tuned"],
    }
    preds, probas, rows = {}, {}, []
    for nm, m in final.items():
        preds[nm] = m.predict(X_test)
        probas[nm] = m.predict_proba(X_test)[:, 1]
        rows.append(metric_row(nm, y_test, preds[nm], probas[nm]))
    rq1_df = pd.DataFrame(rows)
    print(rq1_df.round(4).to_string(index=False))
    _store("RQ1_performa_model.csv", rq1_df)

    for nm in (nm_mnb, nm_lr):
        print("\n", nm)
        print(classification_report(y_test, preds[nm], target_names=["Negative", "Positive"], digits=4))

    # Confusion matrix
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axx, nm in zip(ax, [nm_mnb, nm_lr]):
        cm = confusion_matrix(y_test, preds[nm], labels=[0, 1])
        axx.imshow(cm, cmap="Blues"); axx.grid(False)
        for i in range(2):
            for j in range(2):
                axx.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
        axx.set_xticks([0, 1], ["Negative", "Positive"]); axx.set_yticks([0, 1], ["Negative", "Positive"])
        axx.set_xlabel("Prediksi"); axx.set_ylabel("Aktual"); axx.set_title(nm, fontsize=10)
    save_fig("RQ1_confusion_matrix.png")

    # ROC, PR, Kalibrasi
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for nm in (nm_mnb, nm_lr):
        fpr, tpr, _ = roc_curve(y_test, probas[nm])
        ax[0].plot(fpr, tpr, label=f"{nm} (AUC={roc_auc_score(y_test, probas[nm]):.4f})")
        pr, rc, _ = precision_recall_curve(y_test, probas[nm])
        ax[1].plot(rc, pr, label=f"{nm} (AP={average_precision_score(y_test, probas[nm]):.4f})")
        fy, fx = calibration_curve(y_test, probas[nm], n_bins=10, strategy="uniform")
        ax[2].plot(fx, fy, marker="o", label=f"{nm} (Brier={brier_score_loss(y_test, probas[nm]):.4f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(title="ROC (test)", xlabel="FPR", ylabel="TPR")
    ax[1].set(title="Precision–Recall (test)", xlabel="Recall", ylabel="Precision")
    ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[2].set(title="Reliability diagram", xlabel="Probabilitas prediksi", ylabel="Frekuensi positif")
    for axx in ax:
        axx.legend(fontsize=8)
    save_fig("RQ1_roc_pr_kalibrasi.png")

    # Uji signifikansi: McNemar exact + bootstrap berpasangan
    p_m, p_l = preds[nm_mnb], preds[nm_lr]
    ok_m, ok_l = p_m == y_test, p_l == y_test
    b = int(np.sum(~ok_m & ok_l)); c = int(np.sum(ok_m & ~ok_l))   # b: hanya LR benar, c: hanya MNB benar
    mcnemar_p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)

    rng = np.random.default_rng(SEED + 100)
    n = len(y_test)
    acc_d, f1_d, f1_m, f1_l = (np.empty(N_BOOT) for _ in range(4))
    for i in range(N_BOOT):
        ix = rng.integers(0, n, n)
        yt, pm, pl = y_test[ix], p_m[ix], p_l[ix]
        acc_d[i] = np.mean(pl == yt) - np.mean(pm == yt)
        f1_m[i], f1_l[i] = fast_f1(yt, pm), fast_f1(yt, pl)
        f1_d[i] = f1_l[i] - f1_m[i]
    ci = lambda arr: tuple(np.percentile(arr, [2.5, 97.5]))

    rq1_stats = pd.DataFrame([
        {"Uji": "McNemar exact (hanya LR benar b vs hanya MNB benar c)", "Estimasi": b - c, "CI95 bawah": np.nan,
         "CI95 atas": np.nan, "p-value": mcnemar_p, "Catatan": f"b={b}, c={c}"},
        {"Uji": "Bootstrap Δ Accuracy (LR − MNB)", "Estimasi": np.mean(p_l == y_test) - np.mean(p_m == y_test),
         "CI95 bawah": ci(acc_d)[0], "CI95 atas": ci(acc_d)[1], "p-value": np.nan, "Catatan": "CI tidak memuat 0 → beda"},
        {"Uji": "Bootstrap Δ F1 (LR − MNB)", "Estimasi": fast_f1(y_test, p_l) - fast_f1(y_test, p_m),
         "CI95 bawah": ci(f1_d)[0], "CI95 atas": ci(f1_d)[1], "p-value": np.nan, "Catatan": "CI tidak memuat 0 → beda"},
        {"Uji": "Bootstrap F1 MNB", "Estimasi": fast_f1(y_test, p_m), "CI95 bawah": ci(f1_m)[0],
         "CI95 atas": ci(f1_m)[1], "p-value": np.nan, "Catatan": ""},
        {"Uji": "Bootstrap F1 LR", "Estimasi": fast_f1(y_test, p_l), "CI95 bawah": ci(f1_l)[0],
         "CI95 atas": ci(f1_l)[1], "p-value": np.nan, "Catatan": ""},
    ])
    print(rq1_stats.round(6).to_string(index=False))
    print("Catatan: p-value McNemar yang sangat kecil pada n besar wajar; tafsirkan bersama ukuran efek (Δ F1) dan CI-nya.")
    _store("RQ1_uji_statistik.csv", rq1_stats)
    return dict(rq1_df=rq1_df, rq1_stats=rq1_stats, preds=preds, probas=probas,
                nm_mnb=nm_mnb, nm_lr=nm_lr, mcnemar_p=mcnemar_p)


# --------------------------------------------------------------------------
# RQ2 — Pola kesalahan
# --------------------------------------------------------------------------
def rq2(test, models, r1):
    print("\n[RQ2] Pola kesalahan")
    nm_mnb, nm_lr, rq1_df = r1["nm_mnb"], r1["nm_lr"], r1["rq1_df"]
    negations = get_negations()
    test = test.copy()
    test["pred_mnb"], test["pred_lr"] = r1["preds"][nm_mnb], r1["preds"][nm_lr]
    test["proba_lr"], test["proba_mnb"] = r1["probas"][nm_lr], r1["probas"][nm_mnb]
    test["err_mnb"] = test.pred_mnb != test.label
    test["err_lr"] = test.pred_lr != test.label
    print("Dua model salah:", int((test.err_mnb & test.err_lr).sum()),
          "| hanya MNB salah:", int((test.err_mnb & ~test.err_lr).sum()),
          "| hanya LR salah:", int((~test.err_mnb & test.err_lr).sum()))

    # (a) komposisi FP vs FN
    rows = []
    for nm in (nm_mnb, nm_lr):
        r = rq1_df[rq1_df.Model == nm].iloc[0]
        rows.append({"Model": nm, "FP (negatif diprediksi positif)": r["FP"], "FN (positif diprediksi negatif)": r["FN"],
                     "Total error": r["FP"] + r["FN"], "FN / FP": r["FN"] / max(r["FP"], 1)})
    komposisi = pd.DataFrame(rows)
    print(komposisi.round(3).to_string(index=False))
    _store("RQ2_komposisi_error.csv", komposisi)

    # (b) error vs panjang review (kuartil)
    test["len_bin"] = pd.qcut(test["n_words_raw"], 4, labels=["Q1 pendek", "Q2", "Q3", "Q4 panjang"])
    panjang = (test.groupby("len_bin", observed=True)
               .agg(n=("label", "size"), **{"Error MNB": ("err_mnb", "mean"), "Error LR": ("err_lr", "mean")})
               .reset_index())
    print(panjang.round(4).to_string(index=False))
    _store("RQ2_error_panjang.csv", panjang)

    # (c) error vs jumlah kata negasi
    neg_count = test["text_minimal"].map(lambda s: sum(w in negations for w in re.findall(r"[a-z']+", s)))
    test["neg_bin"] = pd.cut(neg_count, [-1, 0, 2, 5, np.inf], labels=["0", "1–2", "3–5", ">5"])
    negasi = (test.groupby("neg_bin", observed=True)
              .agg(n=("label", "size"), **{"Error MNB": ("err_mnb", "mean"), "Error LR": ("err_lr", "mean")})
              .reset_index())
    print(negasi.round(4).to_string(index=False))
    print("Catatan: review yang panjang cenderung memuat lebih banyak negasi, jadi (b) dan (c) tidak sepenuhnya independen.")
    _store("RQ2_error_negasi.csv", negasi)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    panjang.set_index("len_bin")[["Error MNB", "Error LR"]].plot(kind="bar", ax=ax[0], rot=0)
    ax[0].set_title("Error vs panjang review"); ax[0].set_xlabel("")
    negasi.set_index("neg_bin")[["Error MNB", "Error LR"]].plot(kind="bar", ax=ax[1], rot=0)
    ax[1].set_title("Error vs jumlah kata negasi"); ax[1].set_xlabel("")
    save_fig("RQ2_error_panjang_negasi.png")

    # (d) fitur paling berpengaruh
    lr_t, mnb_t = models["lr_tuned"], models["mnb_tuned"]
    names = np.array(lr_t.named_steps["tfidf"].get_feature_names_out())
    coef = lr_t.named_steps["model"].coef_[0]
    mnb_m = mnb_t.named_steps["model"]
    mnb_score = mnb_m.feature_log_prob_[1] - mnb_m.feature_log_prob_[0]
    names_m = np.array(mnb_t.named_steps["tfidf"].get_feature_names_out())

    def top(names_, score, k=15):
        o = np.argsort(score)
        return pd.DataFrame({"Negatif": names_[o[:k]], "Positif": names_[o[::-1][:k]]})

    fitur_lr, fitur_mnb = top(names, coef), top(names_m, mnb_score)
    print("Top fitur Logistic Regression (koefisien)"); print(fitur_lr.to_string(index=False))
    print("Top fitur MNB (log P(w|pos) − log P(w|neg))"); print(fitur_mnb.to_string(index=False))
    neg_kept = [w for w in sorted(negations) if w in set(names)]
    print(f"Token negasi yang masuk vocabulary: {len(neg_kept)} (contoh: {neg_kept[:8]})")
    _store("RQ2_fitur_LR.csv", fitur_lr); _store("RQ2_fitur_MNB.csv", fitur_mnb)

    # (e) salah klasifikasi paling yakin (LR)
    wrong = test[test.err_lr].copy()
    wrong["conf"] = np.where(wrong.pred_lr == 1, wrong.proba_lr, 1 - wrong.proba_lr)
    contoh = wrong.sort_values("conf", ascending=False).head(8)[["label", "pred_lr", "conf", "review"]].copy()
    contoh["review"] = contoh["review"].str.slice(0, 350) + "..."
    _store("RQ2_contoh_error_LR.csv", contoh.round(3))
    return dict(rq2_komposisi=komposisi, rq2_panjang=panjang, rq2_negasi=negasi)


# --------------------------------------------------------------------------
# RQ3 — Preprocessing & n-gram TF-IDF (dinilai lewat CV data latih)
# --------------------------------------------------------------------------
def rq3(train, test, y_train, y_test, best_alpha, best_C):
    print("\n[RQ3] Preprocessing & n-gram")
    cv5 = make_cv()
    specs = [
        ("MNB", "minimal", "text_minimal", lambda: make_mnb(best_alpha)),
        ("MNB", "advanced", "text_advanced", lambda: make_mnb(best_alpha)),
        ("LR", "minimal", "text_minimal", lambda: make_lr(best_C)),
        ("LR", "advanced", "text_advanced", lambda: make_lr(best_C)),
    ]
    rows, fold = [], {}
    for mdl, prep, col, mk in specs:
        cvr = cross_validate(make_pipe(mk()), train[col], y_train, cv=cv5, scoring=["accuracy", "f1"], n_jobs=-1)
        fold[(mdl, prep)] = cvr["test_f1"]
        fitted = make_pipe(mk()).fit(train[col], y_train)
        pt, pp = fitted.predict(test[col]), fitted.predict_proba(test[col])[:, 1]
        rows.append({"Model": mdl, "Preprocessing": prep,
                     "CV F1 mean": cvr["test_f1"].mean(), "CV F1 std": cvr["test_f1"].std(ddof=1),
                     "CV Acc mean": cvr["test_accuracy"].mean(),
                     "Test Acc": accuracy_score(y_test, pt), "Test F1": f1_score(y_test, pt),
                     "Test ROC-AUC": roc_auc_score(y_test, pp)})
    prep_df = pd.DataFrame(rows)
    print(prep_df.round(4).to_string(index=False))
    _store("RQ3_preprocessing.csv", prep_df)

    delta_rows = []
    for mdl in ("MNB", "LR"):
        d = fold[(mdl, "advanced")] - fold[(mdl, "minimal")]
        tr = prep_df[prep_df.Model == mdl].set_index("Preprocessing")
        delta_rows.append({"Model": mdl, "Δ CV F1 (adv − min)": d.mean(), "Std Δ antar-fold": d.std(ddof=1),
                           "Fold advanced lebih baik": f"{int((d > 0).sum())}/{len(d)}",
                           "Δ Test F1 (adv − min)": tr.loc["advanced", "Test F1"] - tr.loc["minimal", "Test F1"]})
    delta = pd.DataFrame(delta_rows)
    print(delta.round(4).to_string(index=False))
    print("Tafsir: Δ < 0 berarti preprocessing lanjutan TIDAK membantu. Jika konsisten di CV dan test, laporkan apa adanya.")
    _store("RQ3_delta_preprocessing.csv", delta)

    X_train, X_test = train[MAIN_TEXT], test[MAIN_TEXT]
    rows = []
    for mdl, mk in (("MNB", lambda: make_mnb(best_alpha)), ("LR", lambda: make_lr(best_C))):
        for ng in [(1, 1), (1, 2)]:
            cvr = cross_validate(make_pipe(mk(), ng), X_train, y_train, cv=cv5, scoring=["accuracy", "f1"], n_jobs=-1)
            pt = make_pipe(mk(), ng).fit(X_train, y_train).predict(X_test)
            rows.append({"Model": mdl, "ngram_range": str(ng), "CV F1 mean": cvr["test_f1"].mean(),
                         "CV F1 std": cvr["test_f1"].std(ddof=1),
                         "Test Acc": accuracy_score(y_test, pt), "Test F1": f1_score(y_test, pt)})
    ngram = pd.DataFrame(rows)
    print(ngram.round(4).to_string(index=False))
    _store("RQ3_ngram_tfidf.csv", ngram)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    prep_df.assign(lbl=prep_df.Model + "-" + prep_df.Preprocessing).set_index("lbl")[["CV F1 mean", "Test F1"]] \
        .plot(kind="bar", ax=ax[0], ylim=(0.8, 0.95), rot=20)
    ax[0].set_title("RQ3a: preprocessing"); ax[0].set_xlabel("")
    ngram.assign(lbl=ngram.Model + " " + ngram.ngram_range).set_index("lbl")[["CV F1 mean", "Test F1"]] \
        .plot(kind="bar", ax=ax[1], ylim=(0.8, 0.95), rot=20)
    ax[1].set_title("RQ3b: n-gram TF-IDF"); ax[1].set_xlabel("")
    save_fig("RQ3_preprocessing_ngram.png")
    return dict(rq3_prep=prep_df, rq3_delta=delta, rq3_ngram=ngram)


# --------------------------------------------------------------------------
# RQ4 — Sensitivitas hyperparameter & stabilitas (Repeated Stratified K-Fold)
# --------------------------------------------------------------------------
def _grid_table(g, name, p):
    r = pd.DataFrame(g.cv_results_)
    return pd.DataFrame({
        "Model": name, "Hyperparameter": f"{p}=" + r[f"param_model__{p}"].astype(str),
        "Mean CV F1": r["mean_test_score"], "Std CV F1": r["std_test_score"],
        "Mean Train F1": r["mean_train_score"], "Rank": r["rank_test_score"],
    })


def rq4(models, X_train, y_train, best_alpha, best_C):
    print("\n[RQ4] Sensitivitas & stabilitas")
    grid_mnb, grid_lr = models["grid_mnb"], models["grid_lr"]
    hyper = pd.concat([_grid_table(grid_mnb, "Multinomial Naive Bayes", "alpha"),
                       _grid_table(grid_lr, "Logistic Regression", "C")], ignore_index=True)
    hyper["Gap train-CV"] = hyper["Mean Train F1"] - hyper["Mean CV F1"]
    print(hyper.round(4).to_string(index=False))
    _store("RQ4_sensitivitas_hyperparameter.csv", hyper)

    for g, nm in ((grid_mnb, "MNB"), (grid_lr, "LR")):
        r = pd.DataFrame(g.cv_results_).sort_values("rank_test_score")
        gap = r["mean_test_score"].iloc[0] - r["mean_test_score"].iloc[1]
        rng_f1 = r["mean_test_score"].max() - r["mean_test_score"].min()
        print(f"{nm}: rentang CV F1 di seluruh grid = {rng_f1:.4f} | selisih peringkat-1 vs 2 = {gap:.4f} "
              f"(std CV peringkat-1 = {r['std_test_score'].iloc[0]:.4f})"
              + ("  -> peringkat 1 vs 2 tidak jelas berbeda" if gap < r["std_test_score"].iloc[0] else ""))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axx, (nm, grp) in zip(ax, hyper.groupby("Model", sort=False)):
        axx.errorbar(grp["Hyperparameter"], grp["Mean CV F1"], yerr=grp["Std CV F1"], marker="o", capsize=3, label="CV")
        axx.plot(grp["Hyperparameter"], grp["Mean Train F1"], marker="s", ls="--", label="Train")
        axx.set_title(nm); axx.set_ylabel("F1"); axx.legend(); axx.tick_params(axis="x", rotation=20)
    save_fig("RQ4_sensitivitas_hyperparameter.png")

    # Stabilitas
    rcv = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=RQ4_REPEATS, random_state=SEED)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
    cv_models = {"Multinomial Naive Bayes": lambda: make_pipe(make_mnb(best_alpha)),
                 "Logistic Regression": lambda: make_pipe(make_lr(best_C))}
    folds, summ = [], []
    for nm, mk in cv_models.items():
        r = cross_validate(mk(), X_train, y_train, cv=rcv, scoring=scoring, n_jobs=-1)
        row = {"Model": nm}
        for m in scoring:
            v = r[f"test_{m}"]; k = len(v)
            half = t_dist.ppf(0.975, k - 1) * v.std(ddof=1) / np.sqrt(k)
            row[f"{m} mean"] = v.mean(); row[f"{m} std"] = v.std(ddof=1)
            row[f"{m} CI95"] = f"[{v.mean() - half:.4f}, {v.mean() + half:.4f}]"
        summ.append(row)
        for i in range(len(r["test_f1"])):
            folds.append({"Model": nm, "Split": i + 1, **{m: r[f"test_{m}"][i] for m in scoring}})
    stab_summary, stab_splits = pd.DataFrame(summ), pd.DataFrame(folds)
    print(stab_summary.round(4).T.to_string())
    _store("RQ4_stabilitas_ringkasan.csv", stab_summary)
    _store("RQ4_stabilitas_per_split.csv", stab_splits)

    a = stab_splits[stab_splits.Model == "Logistic Regression"].sort_values("Split")["f1"].to_numpy()
    m_ = stab_splits[stab_splits.Model == "Multinomial Naive Bayes"].sort_values("Split")["f1"].to_numpy()
    d = a - m_; k = len(d)
    n_tr_fold = len(y_train) * (CV_SPLITS - 1) / CV_SPLITS
    n_te_fold = len(y_train) / CV_SPLITS
    t_stat = d.mean() / np.sqrt((1 / k + n_te_fold / n_tr_fold) * d.var(ddof=1))   # Nadeau–Bengio
    p_nb = 2 * t_dist.sf(abs(t_stat), k - 1)
    w = wilcoxon(a, m_, alternative="greater")
    tests = pd.DataFrame([
        {"Uji": "Nadeau–Bengio corrected t (two-sided)", "Statistik": t_stat, "p-value": p_nb, "Mean Δ F1 (LR−MNB)": d.mean()},
        {"Uji": "Wilcoxon signed-rank (LR > MNB)", "Statistik": w.statistic, "p-value": w.pvalue, "Mean Δ F1 (LR−MNB)": d.mean()},
    ])
    print(tests.round(6).to_string(index=False))
    print(f"LR lebih tinggi pada {(d > 0).sum()}/{k} split.")
    print("Catatan: p-value minimum Wilcoxon one-sided = %.1e; skor antar-fold tidak independen, utamakan Nadeau–Bengio." % (0.5 ** k))
    _store("RQ4_uji_berpasangan.csv", tests)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    stab_splits.boxplot(column="f1", by="Model", ax=ax[0])
    ax[0].set_title("F1 antar-split"); ax[0].set_xlabel("")
    plt.sca(ax[0]); plt.suptitle("")
    for nm, g in stab_splits.groupby("Model"):
        ax[1].plot(g["Split"], g["f1"], marker="o", label=nm)
    ax[1].set(title="F1 per split", xlabel="Split", ylabel="F1"); ax[1].legend()
    save_fig("RQ4_stabilitas.png")
    return dict(rq4_hyper=hyper, rq4_stab_summary=stab_summary, p_nb=p_nb)


# --------------------------------------------------------------------------
# RQ5 — Trade-off akurasi vs efisiensi
# --------------------------------------------------------------------------
def time_model(name, make_model, X_train, y_train, X_test, repeats=TIMING_REPEATS):
    rec = []
    for r in range(repeats + 1):                       # run ke-0 = warm-up, dibuang
        vec, mdl = make_vectorizer(), make_model()
        t0 = time.perf_counter(); Xtr = vec.fit_transform(X_train); t1 = time.perf_counter()
        mdl.fit(Xtr, y_train);                                      t2 = time.perf_counter()
        Xte = vec.transform(X_test);                                t3 = time.perf_counter()
        mdl.predict(Xte);                                           t4 = time.perf_counter()
        if r > 0:
            rec.append({"vec_fit": t1 - t0, "model_fit": t2 - t1, "vec_transform": t3 - t2, "model_predict": t4 - t3})
    r = pd.DataFrame(rec); n_te = len(X_test)
    r["train_total"] = r.vec_fit + r.model_fit
    r["throughput_e2e"] = n_te / (r.vec_transform + r.model_predict)
    r["throughput_model"] = n_te / r.model_predict
    med, q1, q3 = r.median(), r.quantile(0.25), r.quantile(0.75)
    out = {"Model": name}
    for k, lab in [("vec_fit", "TF-IDF fit (s)"), ("model_fit", "Model fit (s)"), ("train_total", "Train total (s)"),
                   ("vec_transform", "TF-IDF transform test (s)"), ("model_predict", "Model predict (s)")]:
        out[lab] = med[k]; out[lab + " IQR"] = q3[k] - q1[k]
    out["Throughput end-to-end (sampel/s)"] = med["throughput_e2e"]
    out["Throughput model-only (sampel/s)"] = med["throughput_model"]
    return out


def rq5(r1, X_train, y_train, X_test, best_alpha, best_C):
    print("\n[RQ5] Trade-off akurasi dan efisiensi")
    df = pd.DataFrame([
        time_model("Multinomial Naive Bayes", lambda: make_mnb(best_alpha), X_train, y_train, X_test),
        time_model("Logistic Regression", lambda: make_lr(best_C), X_train, y_train, X_test),
    ])
    print(df.round(4).T.to_string())
    _store("RQ5_efisiensi.csv", df)

    t_m, t_l = df.iloc[0], df.iloc[1]
    q_m = r1["rq1_df"][r1["rq1_df"].Model == r1["nm_mnb"]].iloc[0]
    q_l = r1["rq1_df"][r1["rq1_df"].Model == r1["nm_lr"]].iloc[0]
    d_f1, d_acc = q_l["F1-score"] - q_m["F1-score"], q_l["Accuracy"] - q_m["Accuracy"]
    d_sec = t_l["Train total (s)"] - t_m["Train total (s)"]
    tradeoff = pd.DataFrame([{
        "Δ F1 (LR−MNB)": d_f1, "Δ Accuracy (LR−MNB)": d_acc,
        "Δ waktu train (s)": d_sec, "Rasio waktu train LR/MNB": t_l["Train total (s)"] / t_m["Train total (s)"],
        "Rasio waktu prediksi e2e LR/MNB": t_m["Throughput end-to-end (sampel/s)"] / t_l["Throughput end-to-end (sampel/s)"],
        "Rasio waktu prediksi model-only LR/MNB": t_m["Throughput model-only (sampel/s)"] / t_l["Throughput model-only (sampel/s)"],
        "Δ F1 per detik training tambahan": d_f1 / d_sec if d_sec > 0 else np.nan,
    }])
    print(tradeoff.round(5).T.to_string())
    _store("RQ5_tradeoff.csv", tradeoff)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    df.set_index("Model")[["TF-IDF fit (s)", "Model fit (s)"]].plot(kind="bar", stacked=True, ax=ax[0], rot=10)
    ax[0].set_title("Waktu training (median)"); ax[0].set_ylabel("detik"); ax[0].set_xlabel("")
    df.set_index("Model")[["Throughput end-to-end (sampel/s)", "Throughput model-only (sampel/s)"]] \
        .plot(kind="bar", ax=ax[1], logy=True, rot=10)
    ax[1].set_title("Throughput prediksi"); ax[1].set_xlabel("")
    save_fig("RQ5_efisiensi.png")
    print(f"Median dari {TIMING_REPEATS} pengulangan (setelah 1 warm-up). Waktu bergantung pada hardware.")
    return dict(rq5_df=df, d_f1=d_f1)


# --------------------------------------------------------------------------
# Ringkasan otomatis, protokol & ekspor ZIP
# --------------------------------------------------------------------------
def summarize_and_export(meta, models, r1, r2, r3, r4, r5):
    best_alpha, best_C = models["params"]["best_alpha"], models["params"]["best_C"]
    rq1_df, rq1_stats = r1["rq1_df"], r1["rq1_stats"]
    r_m = rq1_df[rq1_df.Model == r1["nm_mnb"]].iloc[0]; r_l = rq1_df[rq1_df.Model == r1["nm_lr"]].iloc[0]
    s_f1 = rq1_stats[rq1_stats.Uji.str.contains("Δ F1")].iloc[0]
    winner = "Logistic Regression" if r_l["F1-score"] > r_m["F1-score"] else "Multinomial Naive Bayes"
    sig = (s_f1["CI95 bawah"] > 0) or (s_f1["CI95 atas"] < 0)
    t_m, t_l = r5["rq5_df"].iloc[0], r5["rq5_df"].iloc[1]

    print("=" * 80); print("RINGKASAN OTOMATIS (per RQ)"); print("=" * 80)
    print(f"Data : {meta['n_unique_reviews']:,} review unik (duplikat dibuang: {meta['n_dup_removed']}); "
          f"train {meta['n_train']:,} / test {meta['n_test']:,}")
    print(f"Model: MNB alpha*={best_alpha} | LR C*={best_C} (dipilih lewat CV pada data latih)\n")
    print(f"RQ1  Performa      : F1 MNB={r_m['F1-score']:.4f} vs LR={r_l['F1-score']:.4f} -> unggul: {winner}")
    print(f"                     Acc MNB={r_m['Accuracy']:.4f} vs LR={r_l['Accuracy']:.4f} | "
          f"ROC-AUC MNB={r_m['ROC-AUC']:.4f} vs LR={r_l['ROC-AUC']:.4f}")
    print(f"                     Δ F1 (LR−MNB)={s_f1['Estimasi']:.4f}, CI95 [{s_f1['CI95 bawah']:.4f}, {s_f1['CI95 atas']:.4f}] "
          f"-> {'berbeda' if sig else 'tidak jelas berbeda'}; McNemar p={r1['mcnemar_p']:.2e}")
    print(f"RQ2  Pola kesalahan: FP MNB={r_m['FP']} LR={r_l['FP']} | FN MNB={r_m['FN']} LR={r_l['FN']}")
    worst = r2["rq2_panjang"].loc[r2["rq2_panjang"]["Error LR"].idxmax(), "len_bin"]
    print(f"                     error LR tertinggi pada kuartil panjang: {worst} | error negasi LR per bin: " +
          ", ".join(f"{r.neg_bin}={r['Error LR']:.3f}" for _, r in r2["rq2_negasi"].iterrows()))
    for _, r in r3["rq3_delta"].iterrows():
        print(f"RQ3  Preprocessing : {r['Model']}: Δ CV F1 (adv−min)={r['Δ CV F1 (adv − min)']:+.4f}, "
              f"Δ Test F1={r['Δ Test F1 (adv − min)']:+.4f}")
    for mdl in ("MNB", "LR"):
        g = r3["rq3_ngram"][r3["rq3_ngram"].Model == mdl].set_index("ngram_range")
        print(f"RQ3  n-gram        : {mdl}: CV F1 (1,1)={g.loc['(1, 1)', 'CV F1 mean']:.4f} -> (1,2)={g.loc['(1, 2)', 'CV F1 mean']:.4f}")
    for nm, tag in (("Multinomial Naive Bayes", "MNB"), ("Logistic Regression", "LR")):
        gsub = r4["rq4_hyper"][r4["rq4_hyper"].Model == nm]
        print(f"RQ4  Sensitivitas  : {tag}: rentang CV F1 antar-hyperparameter = {gsub['Mean CV F1'].max() - gsub['Mean CV F1'].min():.4f}")
    ss = r4["rq4_stab_summary"]
    print(f"RQ4  Stabilitas    : std F1 MNB={ss.iloc[0]['f1 std']:.4f}, LR={ss.iloc[1]['f1 std']:.4f}; Nadeau–Bengio p={r4['p_nb']:.3g}")
    print(f"RQ5  Efisiensi     : train total (median) MNB={t_m['Train total (s)']:.2f}s vs LR={t_l['Train total (s)']:.2f}s "
          f"(rasio {t_l['Train total (s)'] / t_m['Train total (s)']:.2f}×); Δ F1={r5['d_f1']:+.4f}")
    print(f"                     throughput model-only MNB={t_m['Throughput model-only (sampel/s)']:.0f} "
          f"vs LR={t_l['Throughput model-only (sampel/s)']:.0f} sampel/s")
    print("\nSanity: label-shuffle ≈ 0.5 (tidak ada indikasi leakage)")

    protocol = pd.DataFrame([
        {"Setting": "Seed", "Value": SEED},
        {"Setting": "Split", "Value": f"{int((1 - TEST_SIZE) * 100)}:{int(TEST_SIZE * 100)} stratified"},
        {"Setting": "Deduplikasi", "Value": f"exact, sebelum split ({meta['n_dup_removed']} dibuang)"},
        {"Setting": "TF-IDF", "Value": f"max_features={MAX_FEATURES}, ngram=(1,1) utama, (1,2) pada RQ3, sublinear_tf=True, token_pattern={TOKEN_PATTERN}"},
        {"Setting": "Teks utama", "Value": MAIN_TEXT},
        {"Setting": "Negasi dipertahankan", "Value": f"{len(get_negations())} kata (termasuk bentuk n't)"},
        {"Setting": "Tuning", "Value": f"GridSearchCV {CV_SPLITS}-fold, scoring=F1, hanya data latih"},
        {"Setting": "RQ4 stabilitas", "Value": f"RepeatedStratifiedKFold {CV_SPLITS}x{RQ4_REPEATS}"},
        {"Setting": "Bootstrap (RQ1)", "Value": f"{N_BOOT} resampel, seed={SEED + 100}"},
        {"Setting": "Pengulangan timing (RQ5)", "Value": TIMING_REPEATS},
        {"Setting": "Python / sklearn / pandas / numpy / scipy / nltk",
         "Value": f"{platform.python_version()} / {sklearn.__version__} / {pd.__version__} / {np.__version__} / {scipy.__version__} / {nltk.__version__}"},
        {"Setting": "Perbedaan dari jurnal acuan",
         "Value": "Hold-out 70:30 + CV di data latih (acuan: nested 5-fold CV); unigram utama & 50.000 fitur (acuan: uni+bigram, 10.000 fitur); deduplikasi (acuan: tidak)."},
        {"Setting": "Timestamp UTC", "Value": datetime.datetime.now(datetime.timezone.utc).isoformat()},
    ])
    _store("00_protokol_eksperimen.csv", protocol)

    zip_path = REPORTS_DIR / "hasil_validasi_IMDb_RQ1-RQ5.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(TABLE_DIR.glob("*.csv")):
            z.write(p, p.name)
        for p in sorted(FIG_DIR.glob("*.png")):
            z.write(p, p.name)
    print(f"\nSelesai -> {zip_path} | isi: {len(list(TABLE_DIR.glob('*.csv')))} tabel CSV + {len(list(FIG_DIR.glob('*.png')))} gambar")


# --------------------------------------------------------------------------
def main():
    ensure_dirs()
    train, test = load_processed()
    meta = load_meta()
    models = load_models()
    best_alpha, best_C = models["params"]["best_alpha"], models["params"]["best_C"]
    X_train, y_train = get_xy(train)
    X_test, y_test = get_xy(test)

    sanity_checks(X_train, y_train, X_test, y_test)
    r1 = rq1(models, X_test, y_test)
    r2 = rq2(test, models, r1)
    r3 = rq3(train, test, y_train, y_test, best_alpha, best_C)
    r4 = rq4(models, X_train, y_train, best_alpha, best_C)
    r5 = rq5(r1, X_train, y_train, X_test, best_alpha, best_C)
    summarize_and_export(meta, models, r1, r2, r3, r4, r5)


if __name__ == "__main__":
    main()
