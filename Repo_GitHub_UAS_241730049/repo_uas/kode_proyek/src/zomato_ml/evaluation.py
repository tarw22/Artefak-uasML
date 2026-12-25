"""Validasi berbasis waktu, pemilihan model, tuning, threshold, evaluasi test, dan analisis kesalahan per segmen."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate

from .config import (CAPACITY, GRIDS, KESEDERHANAAN, MIN_SEGMEN_N, MIN_SEGMEN_POS, N_BOOT, N_SPLITS, SCORING, SEED)
from .pipeline import buat_pipeline


def kelompok_metrik(y, p, frac=CAPACITY):
    y = np.asarray(y); p = np.asarray(p); k = max(1, int(len(y) * frac)); idx = np.argsort(-p)[:k]
    return {"PR_AUC": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
            "presisi@kapasitas": float(y[idx].mean()), "recall@kapasitas": float(y[idx].sum() / max(1, y.sum()))}


def metrik_threshold(y, p, t):
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec > 0) else float("nan")
    return {"threshold": float(t), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), "precision": prec, "recall": rec,
            "specificity": tn / (tn + fp) if tn + fp else float("nan"), "F1": f1, "ditandai_pct": 100 * (tp + fp) / len(y)}


def validasi_silang(models, X, y, fitur, cv):
    """Semua model memakai X, y, fold, preprocessing, dan metrik yang sama."""
    per_fold = []
    for nama, est in models.items():
        r = cross_validate(buat_pipeline(est, fitur), X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=1, error_score="raise")
        for k in range(cv.get_n_splits()):
            per_fold.append({"model": nama, "lipatan": k + 1, "PR_AUC": r["test_PR_AUC"][k], "ROC_AUC": r["test_ROC_AUC"][k], "Brier": -r["test_Brier"][k],
                             "PR_AUC_latih": r["train_PR_AUC"][k], "waktu_fit_s": r["fit_time"][k], "waktu_prediksi_s": r["score_time"][k]})
    per_fold = pd.DataFrame(per_fold)
    base = per_fold[per_fold["model"] == "baseline"].sort_values("lipatan")["PR_AUC"].to_numpy()
    rows = []
    for nama in models:
        d = per_fold[per_fold["model"] == nama].sort_values("lipatan")
        rows.append({"model": nama, "PR_AUC_mean": d["PR_AUC"].mean(), "PR_AUC_sd": d["PR_AUC"].std(ddof=1), "ROC_AUC_mean": d["ROC_AUC"].mean(),
                     "Brier_mean": d["Brier"].mean(), "PR_AUC_latih": d["PR_AUC_latih"].mean(), "gap_latih_validasi": d["PR_AUC_latih"].mean() - d["PR_AUC"].mean(),
                     "fit_s_mean": d["waktu_fit_s"].mean(), "lipatan_menang_vs_baseline": int((d["PR_AUC"].to_numpy() > base).sum())})
    return per_fold, pd.DataFrame(rows).set_index("model")


def pilih_model_1se(cv_table, n_splits=N_SPLITS):
    """Aturan dibekukan sebelum hasil dilihat: model paling sederhana yang PR-AUC rata-ratanya dalam 1 SE dari yang terbaik."""
    kand = cv_table.loc[KESEDERHANAAN]
    terbaik = kand["PR_AUC_mean"].idxmax()
    se = float(kand.loc[terbaik, "PR_AUC_sd"] / np.sqrt(n_splits))
    layak = [m for m in KESEDERHANAAN if kand.loc[m, "PR_AUC_mean"] >= kand.loc[terbaik, "PR_AUC_mean"] - se]
    return {"terbaik": terbaik, "se": se, "layak_set": layak, "terpilih": layak[0]}


def tuning(terpilih, models, X, y, fitur, cv):
    pipe = buat_pipeline(clone(models[terpilih]), fitur)
    grid = GRIDS[terpilih]
    n_kand = int(np.prod([len(v) for v in grid.values()]))
    search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=1, return_train_score=True, refit=True, error_score="raise")
    t0 = time.perf_counter(); search.fit(X, y); detik = time.perf_counter() - t0
    tr = pd.DataFrame(search.cv_results_)
    lip = np.column_stack([tr[f"split{k}_test_score"] for k in range(cv.get_n_splits())])
    tr["PR_AUC_sd"] = lip.std(axis=1, ddof=1)
    top5 = tr.sort_values("rank_test_score").head(5)[["params", "mean_test_score", "PR_AUC_sd", "mean_train_score", "mean_fit_time", "rank_test_score"]]
    top5 = top5.rename(columns={"mean_test_score": "PR_AUC_mean", "mean_train_score": "PR_AUC_latih", "mean_fit_time": "fit_s"}).reset_index(drop=True)
    top5["params"] = top5["params"].astype(str)
    return search, top5, {"n_kandidat": n_kand, "n_fit": n_kand * cv.get_n_splits() + 1, "detik": detik, "best_params": str(search.best_params_),
                          "best_score": float(search.best_score_), "sd_terbaik": float(top5.iloc[0]["PR_AUC_sd"])}


def threshold_oof(estimator, X, y, cv, capacity=CAPACITY):
    """Threshold operasional dari skor out-of-fold data pengembangan (bukan dari test)."""
    oof = []
    for tr_i, va_i in cv.split(X):
        m = clone(estimator).fit(X.iloc[tr_i], y.iloc[tr_i]); oof.append(m.predict_proba(X.iloc[va_i])[:, 1])
    return float(np.quantile(np.concatenate(oof), 1 - capacity))


def cek_reproduksi(search, X, y, cv):
    """Bangun ulang pipeline final dari definisi + best_params_ dan bandingkan hasilnya (TANPA data test)."""
    ulang = clone(search.estimator).set_params(**search.best_params_).fit(X, y)
    sama_pred = bool(np.allclose(ulang.predict_proba(X)[:, 1], search.best_estimator_.predict_proba(X)[:, 1], atol=1e-9))
    cv_u = cross_validate(clone(search.estimator).set_params(**search.best_params_), X, y, cv=cv, scoring="average_precision", n_jobs=1)["test_score"]
    return {"sama_prediksi": sama_pred, "sama_cv": bool(abs(cv_u.mean() - search.best_score_) < 1e-9), "cv_ulang": float(cv_u.mean()), "cv_asli": float(search.best_score_)}


def evaluasi_test(final_model, Xte, yte, y_dev_mean, T, seed=SEED):
    """Dipanggil SATU kali setelah model dan threshold dikunci."""
    p = final_model.predict_proba(Xte)[:, 1]
    yv = yte.to_numpy(); rng = np.random.default_rng(seed); boot = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, len(yv), len(yv))
        if yv[ix].sum() > 0:
            boot.append(average_precision_score(yv[ix], p[ix]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    base = np.full(len(yv), float(y_dev_mean))
    tabel = [dict(keterangan=k, **metrik_threshold(yv, p, t)) for k, t in [("0,3", 0.3), ("0,5", 0.5), ("0,7", 0.7), ("T* (kapasitas)", T)]]
    return p, {"pr": float(average_precision_score(yv, p)), "roc": float(roc_auc_score(yv, p)), "brier": float(brier_score_loss(yv, p)),
               "ci_lo": float(lo), "ci_hi": float(hi), "pr_base": float(average_precision_score(yv, base)), "prevalensi": float(yv.mean()),
               "n_test": int(len(yv)), "tabel_threshold": tabel}


def analisis_segmen(Xte, yte, prob, T, kolom=("road_traffic_density", "weather_conditions", "multiple_deliveries", "city", "type_of_vehicle", "festival", "type_of_order")):
    ev = Xte.copy(); ev["y"] = yte.to_numpy(); ev["p"] = prob; ev["flag"] = (prob >= T).astype(int)
    rows = []
    for c in [c for c in kolom if c in ev.columns]:
        for v, g in ev.assign(_k=ev[c].astype(str)).groupby("_k"):
            pos = int(g["y"].sum()); n = len(g)
            if n >= MIN_SEGMEN_N and pos >= MIN_SEGMEN_POS:
                tp = int(((g["flag"] == 1) & (g["y"] == 1)).sum()); fp = int(((g["flag"] == 1) & (g["y"] == 0)).sum())
                rows.append({"kolom": c, "nilai": v, "n": n, "prevalensi_lambat": float(g["y"].mean()), "ditandai_pct": float(100 * g["flag"].mean()),
                             "recall": tp / pos, "precision": tp / (tp + fp) if tp + fp else float("nan"), "rata2_skor": float(g["p"].mean())})
    return pd.DataFrame(rows)


def tabel_analisis_kesalahan(seg, prev_dev, prev_test, pr_cv, pr_test, pct_tertandai):
    """Minimal tiga temuan: tiga segmen recall terendah, satu segmen precision terendah, dan pergeseran periode."""
    def baris(r, pesan):
        return {"temuan": f"{pesan}: {r['kolom']} = {r['nilai']} (n={int(r['n'])})",
                "bukti": f"recall {r['recall']:.3f}, precision {r['precision']:.3f}, prevalensi lambat {r['prevalensi_lambat']:.3f}, ditandai {r['ditandai_pct']:.1f}%, rata-rata skor {r['rata2_skor']:.3f}",
                "kemungkinan_penyebab": "Dugaan (belum diuji): pola lambat pada segmen ini kurang terwakili fitur yang ada, atau segmen jarang pada periode latih.",
                "kategori_masalah": "data / representasi",
                "usulan_uji": "Tambahkan fitur interaksi atau bobot sampel pada segmen; evaluasi recall segmen pada validasi berbasis waktu."}
    rows = []
    if len(seg):
        for _, r in seg.sort_values("recall").head(3).iterrows():
            rows.append(baris(r, "Recall rendah"))
        fp = seg[seg["ditandai_pct"] > 0].sort_values("precision").head(1)
        for _, r in fp.iterrows():
            d = baris(r, "Precision terendah (banyak false positive)"); d["kategori_masalah"] = "model / threshold"; rows.append(d)
    rows.append({"temuan": "Pergeseran periode antara pengembangan dan test",
                 "bukti": f"prevalensi lambat {prev_dev:.3f} vs {prev_test:.3f}; PR-AUC CV {pr_cv:.4f} vs test {pr_test:.4f}; T* menandai {pct_tertandai:.1f}% pesanan test (target {100 * CAPACITY:.0f}%)",
                 "kemungkinan_penyebab": "Dugaan: komposisi pesanan berubah antar periode sehingga skor dan threshold masa lalu kurang cocok.",
                 "kategori_masalah": "data / evaluasi", "usulan_uji": "Pantau prevalensi dan proporsi tertandai; latih ulang dengan data terbaru; evaluasi kalibrasi."})
    return pd.DataFrame(rows)
